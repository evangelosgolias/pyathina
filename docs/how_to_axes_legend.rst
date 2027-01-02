.. _axes-legend:
.. _graph-look:

Axes, titles, legend and drawing
================================

Make a graph or an image ready for a paper or a slide in its own window: **double-click what you want to change**.

.. figure:: _static/manual/axes-before-after.png
   :alt: Two spectra as athina draws them, and the same graph with typed titles, names, range, ticks and a frame.
   :width: 100%

   The same graph before and after.

Only the look changes. The data keep their names and units, and measurements, calculations and exported numbers use
them as before.

What to do with the mouse
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - To
     - Do this
   * - Set the range, ticks and numbers of an axis
     - **Double-click its numbers**, or **Graph > Axes…**, or right-click > **Axis…**
   * - Change the title of an axis
     - **Double-click it** and type. Return or a click elsewhere takes it, Esc does not. Nothing typed brings the
       automatic title back.
   * - Change the title above the graph
     - **Double-click it** and type. Nothing typed takes it away, and the graph gets its room.
   * - Show or hide the title above the graph
     - Right-click > **Title**. On a graph without one you type it there.
   * - Rename a curve in the legend
     - **Double-click its name** and type
   * - Show or hide the legend, also of one curve
     - **Graph > Legend**, or right-click > **Legend**
   * - Put the names in the legend in another order
     - **Drag a name** up or down; a line shows where it goes. Each name keeps its color and its curve, and the curves
       stay as they lie over each other. A curve that you add later comes last.
   * - Move the legend
     - **Drag** it by the line beside a name, or drag a name out of it
   * - Change the color, line or symbols of a curve
     - **Double-click the curve**
   * - Write on the graph, draw arrows and shapes
     - **⌘T** (:ref:`below <drawing-on-graphs>`)
   * - See the whole graph again
     - Double-click beside the curves, or **⌘A**

This works in the windows of line, z, t and XPS profiles, in saved profiles and in the window with all saved profiles.
Plane profiles and images have no legend and no curves; the rest is the same (:ref:`image-axes`).

.. _axis-dialog:

The dialog Axis
---------------

.. figure:: _static/manual/axes-dialog.png
   :alt: The graph with the dialog Axis beside it. The typed values are black, the automatic ones gray.
   :width: 100%

   The graph follows while you type.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Box
     - What it sets
   * - **Axis**
     - Which axis you change: **Bottom**, **Left** or **All**. **All** sets the minor ticks, where ticks point, labels,
       decimals and text size of all axes at once; a box is empty where the axes differ. What belongs to one axis is gray
       there.
   * - **Title**
     - The words beside the axis, with the :ref:`codes <typed-codes>` below.
   * - **Range**
     - The lowest and the highest number. One of the two boxes can stay automatic.
   * - **Reverse**
     - The axis runs the other way: from high to low in a graph, as for binding energies. It is ticked by itself where
       athina draws an axis so. A range typed from high to low ticks it, too. Only the drawing turns: the data, their
       order and what you measure stay, and so does a zoom.
   * - **Ticks every**
     - The step from one number to the next.
   * - **Minor ticks**
     - How many small ticks stand between two numbers; 0 for none.
   * - **Ticks point**
     - **Grid lines**, **Inside**, **Outside** or **No ticks**.
   * - **Labels**
     - What is written at the axis: **Numbers and title**, **Title only** or **None**. The graph takes the free room; the
       ticks and the frame stay. Right-click > **Axis…** is the way back when nothing is left to double-click.
   * - **Decimals**
     - Digits after the point.
   * - **Text size**
     - Of the numbers and the title of this axis, from 4 to 72 points.
   * - **Frame on all four sides**
     - Lines above and at the right too. Ticks that point inside stand there as well.

* **Gray is automatic, black is yours** (white in the dark appearance). A gray value follows when you zoom; a black one
  stays. Empty a box and it is automatic again.
* **All Automatic** does so for all boxes of this axis, and takes the frame away. For **All** the titles and ranges stay.
* **Autoscale** (⌘A) comes back to the range you typed.
* **Save default** makes new graphs of the same kind begin like this one: ticks, minor ticks, labels, decimals and text
  size of both axes, the frame and the legend. Titles, ranges and **Ticks every** are not kept. The kinds are line, z, t, plane
  and XPS profiles and saved profiles. Open windows stay as they are. To clear a default, press **All Automatic** for
  **All**, have the legend as in a new graph, and press **Save default** again.
* In the :doc:`console <console_guide>`, ``ModifyGraph noLabel(bottom)=1`` leaves the title only, ``=2`` nothing and
  ``=0`` brings both back, as in Igor; without ``(bottom)`` it is for all axes of the graph or image in front.
* On a log axis **Ticks every**, **Minor ticks** and **Decimals** do nothing.

.. _typed-codes:

Subscripts, superscripts and Greek letters
------------------------------------------

In titles, also the one above the graph, in names in the legend and in text you draw:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - You type
     - You see
   * - ``m_{spin}``
     - m\ :sub:`spin`
   * - ``10^{-9} mbar``
     - 10\ :sup:`−9` mbar
   * - ``\mu_{B}``, ``\mum``, ``\alpha``, ``\Delta``: Greek letters by their LaTeX names
     - µ\ :sub:`B`, µm, α, Δ
   * - ``\AA^{-1}``, ``\deg``, ``\pm``, ``\times``, ``\cdot``, ``\minus``
     - Å\ :sup:`−1`, °, ±, ×, ·, −
   * - ``Fe_plus``, ``x^2``: without braces, as typed
     - Fe_plus, x^2

.. _image-axes:

Images
------

.. figure:: _static/manual/axes-image.png
   :alt: A layer of a band map with typed titles, range and ticks, and the dialog Axis beside it.
   :width: 85%

   A layer of a band map, its axes from −1 to 1.

Images and stacks have the same dialog for the axes above and at the left, and so have the three views of the
:doc:`Slice viewer <basics/slice_viewer>`. All layers share it. What is different:

* **Range** is the part of the image you see, up to its edge where a box is automatic.
* **Reverse** turns the image over, against the way athina draws it: with y downwards, and in the x–y view of the Slice
  viewer as **y up** says. The regions, lines, cursors, drawings, arrows and color wheels on the image turn with it, and
  all coordinates stay as they are. **Rotate Image…** is what turns the data.
* With **1:1** on, a range typed for one axis is shown from end to end, and as much of the other axis as has room. With a
  range on both you see all of both, and more along one of them.
* **Ticks point** has **Outside** and **No ticks** only, since other ticks would lie on the image. There is no frame.
* **Save default** is for all new images.
* An axis whose numbers are all below 1 shows them in thousandths, with (x0.001) after the title: 400 for 0.4. In the
  dialog they are 0.4 all the same.

.. _drawing-on-graphs:

Drawing on a graph
------------------

.. figure:: _static/manual/axes-drawing.png
   :alt: The graph with the names of its two peaks and an arrow drawn on it, and the drawing tools.
   :width: 100%

   Text and an arrow on a saved profile, and the drawing tools.

**⌘T**, or right-click > **Drawing tools**, opens the tools for text, lines, arrows and shapes. They are the same as on
images (:ref:`drawing`) and work on the profile windows named above.

* **Pin to: Graph** keeps an object at its numbers on the axes when you zoom, also on a log axis. **Window** keeps it at
  its place in the window.
* While the tools are open the mouse draws: press **Done** to use cursors, titles and legend again.
* **Scale bar…** and **Color wheel…** are gray on a graph of curves. A plane profile is an image and has them.
* Right-click > **Clear drawings** removes everything drawn on the graph without opening the tools; ⌘T, then ⌘Z brings it
  back.
* The drawing belongs to the window, not to the profile. It shows in a copy, an export and a figure.

In the windows of the tools
---------------------------

The graphs of **Peak fitting**, **XMCD sum rules**, the fits of one pixel (**Inspect Moment Maps** and **Inspect XMLD
Fit**), **XPS background**, **Baseline**, **Spectral PCA**, **Reference fit** and **Stitch Spectra**, and the profiles in
the column of the **Slice viewer**, have the dialog, the titles and, where there is one, the legend.

* The look lasts **while the window is open** and is not kept with the experiment. So it is with the three views of the
  Slice viewer.
* These graphs have no **Save default**, and the drawing tools do not work on them.
* Two graphs under each other share the range of their x axis, and **Reverse**.
* **Invert Axis** in the right-click menu of a graph turns that one graph only, and **All Automatic** leaves it so. Turn it back
  in the same menu.
* The purple axes at the right of the sum rules cannot be changed.

On the figure page
------------------

A panel has the look of its window: titles, range, ticks, frame, legend and drawing (:doc:`figure_page`). Above it
stands the title that you typed; the name of a dataset, which a window puts there, does not. Double-click
the numbers of an axis there for the same dialog. What you type on the page is for this panel only, and stays when the
window changes. All text has the size of the journal, so there is no **Text size**.

When the axis shows something else
----------------------------------

A range in eV says nothing about an axis in meV. So when an axis gets another scale or unit, or shows a derivative or a
Fourier transform, it is automatic again, or as your saved default has it. The same holds for an axis of an image that is
cropped, turned or scaled. Type the title and the range once more if you want them.

The other axis keeps its look. A drawing stays at its numbers: move it if it no longer fits.

When an open profile window or **XMCD sum rules** comes to show another dataset, the name you typed for its curve in the
legend goes, and comes back with its dataset. Titles, also the one you typed above the graph, ranges and the
drawing stay; a message in the window says so.

What is kept
------------

* **Save Experiment** keeps the look and the drawing of every open window of a profile, for a saved profile also its
  Plot Options (log axes, grid), and the look of the axes of every open image. (What you draw on an image is kept with the dataset.)
* **Closing the window ends its look.** Opened again from the Data Browser, the graph is as new. To keep it, choose
  **Graph > Save Graph…**: a :ref:`saved graph <saved-graphs>` opens again as it was, with all its curves, its legend and
  its axes. Or put it in a figure (**Graph > New Figure**), which keeps its look too.
* **Save default** is kept on this computer, for all experiments.

Example: from a Z profile to a figure
-------------------------------------

With **File > Open Example Experiment**:

1. **The curves.** Double-click ``Fe_plus`` and move the slider to about 708 eV. Shift-drag a rectangle inside the upper
   triangle, press **Z**, then **Save**. Drag the rectangle into the lower triangle and press **Save** again. Close the
   live profile, double-click ``Fe_plus_zprof`` in the Data Browser, and drag ``Fe_plus_zprof_0`` onto its graph.
2. **The words.** Right-click > **Legend**. Double-click its two names and type ``\sigma^{+}, upper domain`` and
   ``\sigma^{+}, lower domain``; drag the legend to the lower right. Double-click **Mean value** and type
   ``Electron yield (counts)``.
3. **The axes.** Double-click the numbers of the energy axis. **Range** 700 to 730, **Ticks every** 10, **Minor ticks** 1,
   **Ticks point** Inside, and tick the frame. Then double-click the numbers at the left:
   **Range** 1500 to 4500, **Ticks every** 1000, and the rest as before.
4. **The peaks.** Press **⌘T**, choose the text tool, click beside the first peak and type ``L_{3}``, then ``L_{2}`` at the
   second. Press **Done**.
5. **The figure.** **Graph > New Figure** takes the windows that are open; untick the image under **Panels ▾** if you want
   the graph alone. Choose the journal and the width, then **Export…**
