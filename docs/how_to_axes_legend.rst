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
   * - Change the font, size, color or style of a title, of numbers or of a name in the legend
     - Right-click it > **Text…**, or **Graph > Text…** (:ref:`below <text-window>`)
   * - Show or hide the legend, also of one curve
     - **Graph > Legend**, or right-click > **Legend**
   * - Put the names in the legend in another order
     - **Drag a name** up or down; a line shows where it goes. Each name keeps its color and its curve, and the curves
       stay as they lie over each other. A curve that you add later comes last.
   * - Move the legend
     - **Drag** it by the line beside a name, or drag a name out of it
   * - Change how a curve is drawn: color, line, markers, bars, fill, error bars
     - **Double-click the curve** (:ref:`below <curves-window>`)
   * - Move a curve, or make it higher
     - **Hold the mouse on it** for a moment, then drag; with Option (Alt) it gets higher or lower
       (:ref:`below <move-a-curve>`)
   * - Give a curve an axis of its own at the right
     - Right-click the curve > **Move to Right Axis** (:ref:`below <right-axis>`)
   * - Show the derivative or the Fourier transform
     - Right-click beside the curves > **Show as** (:ref:`below <show-as>`)
   * - Write on the graph, draw arrows and shapes
     - **⌘T** (:ref:`below <drawing-on-graphs>`)
   * - See the whole graph again
     - Double-click beside the curves, or **⌘A**

The right-click menu is short and depends on what is under the mouse: a curve, an axis or the rest of the graph.

This works in the windows of line, z, t and XPS profiles, in saved profiles and in the window with all saved profiles,
where the curves keep athina's look. Plane profiles and images have no legend and no curves; the rest is the same
(:ref:`image-axes`).

.. _axis-dialog:

The dialog Axis
---------------

.. figure:: _static/manual/axes-dialog.png
   :alt: The graph with the dialog Axis beside it. The typed values are black, the automatic ones gray.
   :width: 100%

   The graph follows while you type. **Apply** keeps the changes, **Cancel** takes them back.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Box
     - What it sets
   * - **Axis**
     - Which axis you change: **Bottom**, **Left**, **Right** where there is one, or **All**. **All** sets the scale, grid, minor ticks, where ticks point, labels and
       decimals of all axes at once; a box is empty where the axes differ. What belongs to one axis is gray
       there.
   * - **Title**
     - The words beside the axis, with the :ref:`codes <typed-codes>` below.
   * - **Range**
     - The lowest and the highest number. One of the two boxes can stay automatic.
   * - **Autoscale**
     - From the lowest to the highest number of the curves on this axis, in place of a typed range or a zoom: also for a
       curve that you multiplied or moved. For an image, all of it.
   * - **Reverse**
     - The axis runs the other way: from high to low in a graph, as for binding energies. It is ticked by itself where
       athina draws an axis so. A range typed from high to low ticks it, too. Only the drawing turns: the data, their
       order and what you measure stay, and so does a zoom.
   * - **Scale**
     - **Linear** or **Log**. Points at zero and below have no place on a log axis.
   * - **Ticks every**
     - The step from one number to the next.
   * - **Minor ticks**
     - How many small ticks stand between two numbers; 0 for none.
   * - **Ticks point**
     - **Inside**, **Outside** or **No ticks**.
   * - **Grid**
     - Lines across the graph in place of the ticks of this axis.
   * - **Labels**
     - What is written at the axis: **Numbers and title**, **Title only** or **None**. The graph takes the free room; the
       ticks and the frame stay. Right-click > **Axis…** is the way back when nothing is left to double-click.
   * - **Decimals**
     - Digits after the point.
   * - **Frame on all four sides**
     - Lines above and at the right too. Ticks that point inside stand there as well.

* **Apply** keeps the changes, and the window stays open. **Cancel** closes it and puts the axes back as they were when you
  last pressed **Apply**, or as they were before your first change: all axes you changed, not only the one you see. Esc and
  the close button of the window do the same. If you close the graph first, the changes stay.
* **Gray is automatic, black is yours** (white in the dark appearance). A gray value follows when you zoom; a black one
  stays. Empty a box and it is automatic again.
* **All Automatic** does so for all boxes of this axis, and takes the frame away. For **All** the titles and ranges stay.
  Fonts, sizes and colors belong to the window Text.
* The key for Autoscale (⌘A) comes back to the range you typed. The button **Autoscale** here puts the curves' own range in
  its place.
* On a figure page there is no button **Autoscale**: a panel shows what its window shows.
* **Save default** makes new graphs of the same kind begin like this one: ticks, minor ticks, labels and decimals
  of both axes, the frame, the legend and the styles of the texts. Titles, ranges and **Ticks every** are not kept. The kinds are line, z, t, plane
  and XPS profiles and saved profiles. Open windows stay as they are. To clear a default, press **All Automatic** for
  **All**, press **Automatic** for **All** in the window Text, have the legend as in a new graph, and press **Save default**
  again.
* In the :doc:`console <console_guide>`, ``ModifyGraph noLabel(bottom)=1`` leaves the title only, ``=2`` nothing and
  ``=0`` brings both back, as in Igor; without ``(bottom)`` it is for all axes of the graph or image in front.
* On a log axis **Ticks every**, **Minor ticks** and **Decimals** do nothing.

* Right-click an axis for its short menu: **Axis…**, **Text…**, **Log**, **Grid** and **Reverse**.

.. _curves-window:

The window Curves
-----------------

Double-click a curve, press **Style**, or choose right-click > **Curves…**. At the left are the curves of the graph. Select
several, with ⌘ or ⇧, and a change is for all of them; the boxes show the first. The graph follows at once.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Box
     - What it sets
   * - **Axis**
     - **Left** or **Right** (:ref:`right-axis`).
   * - **Color**, **Show**
     - The color, and its opacity: 100 % hides what is behind. Without **Show** the curve stays in the graph and is not drawn.
   * - **Mode**
     - **Lines between points**, **Sticks to zero**, **Markers**, **Lines and markers** or **Bars**. A bar goes from the x of its
       point to that of the next one; the last bar is as wide as the one before it.
   * - **Line**, **Marker**
     - Size and style of the line, size and shape of the markers. What does nothing in a mode is gray.
   * - **Fill to zero**
     - Fills between the curve and zero, with a color and an opacity of its own.
   * - **Error bars**
     - :ref:`Below <error-bars>`.
   * - **Offset**, **Multiplier**
     - Where the curve is drawn: **multiplier × data + offset**, along x and y. A multiplier of 1 or 0 is none.

* **Automatic** gives the chosen curves the look of athina again. Axis, offset, multiplier and error bars stay.
* **Save default** makes new curves begin like this one, without its axis, offset, multiplier and error bars.
* Right-click a curve for **Bring to Front**, **Send to Back** and **Hide**. The curves of one axis lie together, over or under those of
  the other.

.. _move-a-curve:

Move a curve
------------

Hold the mouse still on a curve for about half a second, and the curve goes with the mouse. The offset stands in the lower left corner.

* **Shift**: only along x or only along y.
* **Option (Alt)**: changes the Y multiplier. Zero stays where it is, or the value of cursor A when that is on this curve.
* **Esc** puts the curve back while you drag, **⌘Z** after that. Right-click the curve > **Remove Offset** does so at any time.
* On a log axis the drag changes the multiplier: the curve keeps its shape.

**Your data stay as they are.** Cursors on the curve, fits, copied values and exported numbers are those of the data, not of the place
where the curve is drawn. Free cursors and **Measure** read the axes: of a curve drawn ×10 they give a height ten times too large.
While a curve is moved or multiplied, a line under the graph says so.

.. _right-axis:

The right axis
--------------

For two curves with other values, such as an XAS spectrum and its XMCD: right-click one of them > **Move to Right Axis**.

* The right axis has its own range, title, ticks and scale, in the windows Axis and Text. Its title is that of the first curve on it.
* x is common. Dragging and zooming in the graph change both; the wheel over an axis changes only this one; ⌘A shows everything.
* The axis is there as long as a curve uses it, also a hidden one. With all curves at the right there is no left axis.
* The curve of **Compare** is at the right from the beginning. Move it to the left to see both with one axis.

.. _error-bars:

Error bars
----------

Tick **Error bars** in the window Curves. **Options…** has for Y and for X:

* **% of value**, **Square root of value** (for counts) or **Constant**;
* **Dataset +/−**: the errors are in 1D datasets of the experiment with as many points as the curve, one for the errors upwards (or to
  the right) and one for the others. **Same as plus** takes the first for both, **None** draws no bars on that side. Errors in meV are
  converted for a curve in eV; without a unit they are in that of the curve.
  The first error belongs to the first point, and so on. A line under the graph tells you when the unit cannot be converted (% for
  counts), or when x of the errors runs the other way.

**Shading instead of bars** draws a band along the curve. The other boxes set the size and color of the bars and their caps.

* Errors are of the data: a multiplier of the curve multiplies them, too.
* A point without an error (NaN) has no bar. On a log axis a bar that ends below zero goes down to the edge.
* When a dataset with errors changes, the bars follow. When it has another number of points then, or is gone, the bars are not drawn and the line
  under the graph says so.
* A derivative or a Fourier transform has no error bars.
* **Export…** as CSV and **Export Profiles…** write the curves without the errors. Errors in datasets can be exported as profiles
  of their own.

.. _show-as:

Show as
-------

Right-click beside the curves > **Show as**:

* **Data**, **Derivative**, **Fourier Transform (FFT)** or **Y Against Y′**: one of them, for all curves of the graph.
* **Subtract Mean** takes the mean off each curve, and **Average Curve** adds the mean of the curves at the left axis.

Only the drawing changes, not the data.

.. _text-window:

The window Text
---------------

Right-click > **Text…** sets how each text of the graph looks. Right-click a title, the numbers of an axis or a name in the
legend, and that text is chosen.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Box
     - What it sets
   * - **Text of**
     - Which text you change: the title, the title or the numbers of an axis, one name in the legend, **Legend, all names**,
       or **All**.
   * - **Words**
     - What is written, with the :ref:`codes <typed-codes>` below. Empty it and the automatic words come back. It is gray
       for numbers and for several texts.
   * - **Font**
     - One of the fonts of this computer, or **Automatic**.
   * - **Size**
     - From 4 to 72 points. The graph makes room for larger text.
   * - **Color**
     - **Automatic** is black, and light in the dark appearance. A color you choose stays in both.
   * - **Style**
     - **B** bold, **I** italic, **U** underline, **S** strikethrough.

* **Only some letters:** select them in **Words**, then choose font, size, color or style. athina writes the code around
  them.
* A box is empty where several texts differ. What you choose there is for all of them.
* **Automatic** gives this text, or all of them, the look of athina again. The words stay.
* **Save default** makes new graphs of the same kind begin with these styles, as in the dialog Axis, which has the same
  button. Of a legend it keeps the style of all names, not that of one name. Words are not kept.
* The style of a name stays with its curve, also in another order.
* **File > Export > Graphics…** of an image has a **Text size**: it goes before the sizes set here. With **Same as window** these
  stay.

.. _typed-codes:

Codes in typed words
--------------------

In titles, also the one above the graph, in names in the legend, in text you draw and in the words of a
:doc:`figure page <figure_page>`:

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
   * - ``\b{bold}``, ``\i{italic}``
     - **bold**, *italic*
   * - ``\u{text}``, ``\s{text}``
     - underlined text, text struck through
   * - ``\red{text}``, ``\#1976d2{text}``
     - Text in this color: an English name or a number
   * - ``\16{text}``
     - Text of 16 points (4 to 72)
   * - ``\Arial{text}``, ``\Times{text}``
     - Text in this font. The first word of its name is enough: ``\Times`` is Times New Roman.
   * - ``\red,b,16{text}``
     - All of them at once
   * - ``\b{Fe L_{3}} edge``
     - **Fe L**\ :sub:`3` edge, with a bold 3: codes can stand in each other
   * - ``Fe_plus``, ``x^2``: without braces, as typed
     - Fe_plus, x^2

The rule is always the same: a backslash, what you want, and the letters in braces. A code that athina does not know, such as
a font that is not on this computer, or a brace that is not closed, stays as you typed it. A Greek letter or a sign
before a brace stays one: ``\mu{B}`` is µ{B}. The codes of Igor Pro, such as ``\f01`` and ``\Z16``, are not used here.
Names of datasets are never read as codes.

.. _image-axes:

Images
------

.. figure:: _static/manual/axes-image.png
   :alt: A layer of a band map with typed titles, range and ticks, and the dialog Axis beside it.
   :width: 85%

   A layer of a band map, its axes from −1 to 1.

Images and stacks have the same dialog and the same window Text for the axes above and at the left, and so have the three views of the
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
the column of the **Slice viewer**, have the dialog, the window Text, the titles and, where there is one, the legend.

* The look lasts **while the window is open** and is not kept with the experiment. So it is with the three views of the
  Slice viewer.
* These graphs have no **Save default**, and the drawing tools do not work on them.
* Two graphs under each other share the range of their x axis, and **Reverse**.
* The window Curves, the right axis and error bars are not for these graphs.
* The purple axes at the right of the sum rules cannot be changed.

On the figure page
------------------

A panel has the look of its window: curves, axes, titles, range, ticks, frame, legend and drawing (:doc:`figure_page`). Above it
stands the title that you typed; the name of a dataset, which a window puts there, does not. Double-click
the numbers of an axis there for the same dialog. What you type on the page is for this panel only, and stays when the
window changes.

Colors, bold, italic, underline and strikethrough come from the window, and the codes work in words you type on the page.
The font and the size are those of the journal for all text: a font or a size set in the window is not used there.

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

* **Save Experiment** keeps the look and the drawing of every open window of a profile, for a saved profile also **Show
  as** and log axes, and the look of the axes of every open image. (What you draw on an image is kept with the dataset.)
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
