Image window
============

Look at an image or stack, set its contrast, zoom, and select regions. The
mouse works as in Igor Pro: drag a **marquee**, then click inside it for a
menu.

.. figure:: ../_static/manual/image-window.png
   :alt: An image window with a marquee, an ROI and the histogram shown.
   :width: 100%

   Double-click a dataset in the :doc:`data_browser` to open it.

1. **Hist** — the histogram and, under the toolbar, its controls: **Auto**,
   **µ±3σ**, **Lock** (keeps contrast while you change layers) and the numeric
   limits.
2. **Auto · µ±3σ** — contrast from minimum–maximum, or mean ± 3 standard
   deviations, of the marquee or else the visible area. Levels always apply to
   the whole image.
3. **1:1** and **Tight** (**t**) — see below; highlighted while on.
4. **Layers** — the slider under the toolbar. Drag, type a layer number, or
   scroll over the image. Layers count from 0: the last of 21 layers reads
   **20/20**. 4D data have a **Chunk** slider above it
   (:doc:`four_d`).
5. **Marquee** — drag to draw. Click inside for its menu.
6. **ROI** — the region used by profiles and ROI-based operations.

The mouse
---------

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Do
     - Result
   * - Drag
     - Draw a marquee. Drag inside it to move it; click outside to remove it.
   * - Click inside the marquee
     - The marquee menu (below).
   * - Shift-drag
     - Draw a rectangle ROI.
   * - Click inside the ROI
     - The ROI menu (below). Drag it or its handles to move or resize it.
   * - Shift-click outside the ROI
     - Remove it (any shape).
   * - Option-drag (or middle-drag)
     - Pan.
   * - Scroll / Shift-scroll
     - Change layer / zoom.
   * - ← / → (⇧ for 10)
     - Previous / next layer.
   * - ↑ / ↓ (⇧ for 10)
     - Next / previous chunk of 4D data.
   * - Double-click empty space, or ⌘A
     - Autoscale (fit the image). The **A** button that appears in the top-left
       corner does the same.
   * - ⌘Z
     - Previous view (zooms, pans and autoscales are remembered).
   * - Right-click
     - Autoscale, Previous view, **Save current view** (the visible part as a
       new image ``<name>_view``, all layers), Apply saved ROI, the two
       remove items (:ref:`below <remove-from-window>`), then pyqtgraph's
       view and export options.
   * - ⌘⌫
     - **Close and remove dataset…** (asks first).

The marquee menu
----------------

.. image:: ../_static/manual/marquee-menu.png
   :alt: The marquee menu.
   :align: right
   :width: 200px

* **Expand / Shrink** (also horizontal or vertical only) — zoom into the
  marquee, or out so the view fits into it.
* **Autoscale**, **Previous view**.
* **Z-profile** — the marquee becomes the ROI and the
  :doc:`z-profile <z_profile>` opens.
* **Save ROI** — makes it the ROI and remembers it; **Apply saved ROI** puts
  it on any other image.
* **ROI stats** — Igor-style statistics of the region on this layer.
* **Partition region** — a new image ``<name>_PART``, all layers, even sizes.
  **Partition square region** makes it square.
* **Auto contrast here** — levels from this area, held with **Lock** until
  you press **Auto**.

.. rst-class:: clearfix

The ROI menu
------------

.. image:: ../_static/manual/roi-menu.png
   :alt: The ROI menu.
   :align: right
   :width: 200px

Click inside the ROI: **Z-profile**, **Save ROI**, **ROI stats**,
**Partition region**, **Partition square region** and **Remove ROI**.
Region items need a rectangle; circles, ellipses and polygons (from the
Profilers **Draw** buttons) offer **Z-profile** and **Remove ROI**.

Zooming never changes the ROI, and the ROI never changes the contrast. With
a marquee on the image, **FFT** (⇧F) transforms the marked region only.

.. rst-class:: clearfix

.. _remove-from-window:

Removing data from the window
-----------------------------

Right-click the image:

* **Remove backup (<name>_undo, size)** — removes only the backup that
  operations which change a dataset keep for **Restore from backup**. The
  window and its data stay. Greyed out when there is no backup.
* **Close and remove dataset…** (⌘⌫) — closes the dataset's windows and
  removes it, with its backup, from the experiment. It asks first; there is
  no undo.

A backup can only restore its own dataset, so it goes with it: the Data
Browser's **Remove** takes it along too, and says so.

Good to know
------------

* The origin is at the top left: X runs along the top and Y down the left side.
* A new window opens with square pixels and fitted to its image. This applies
  when X and Y have the same units and the image is at most 5 times longer
  than it is wide; other images fill the window.
* The **1:1** and **Tight** buttons start off, so you can resize and zoom
  freely. Turn on **1:1** to keep the pixels square, **Tight** to keep the
  window fitted to the image.
* **Copy** (or ⌘C) copies the figure with axes, for slides and notes.
* **Processing > Stack/image operations > Partition wave / Partition layer**
  cut the marquee (or the ROI) from all layers or the shown layer.

See also: :doc:`z_profile` · :doc:`line_profile` · :doc:`shortcuts`
