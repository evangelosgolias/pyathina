.. _figure-page:

Figures with panels (a), (b), (c)
=================================

**Graph > New Figure** makes a page for a paper from the windows that are open: images
and graphs, with letters, scale bars, color bars and one size of text. Each panel
follows its window. Change the colors, the zoom or a drawing there, and the page has it
a moment later.

.. figure:: _static/manual/figure-page.png
   :alt: A page of one column with a spectrum and three images, their letters and scale bars
   :width: 85%

   Four windows of the example experiment on a page for Physical Review

1. **Panels ▾** — what is in the figure. Tick open windows and saved graphs.
2. **For** — the journal. It gives the widths, the size of the text, the letters and the
   greatest height.
3. **Width** — one or two columns, or type any width in mm.
4. **The panel you clicked**: its dataset, scale bar or axes, color bar, legend.
   **Show Window** brings the window it follows to the front, or opens one that looks as
   the panel. "Kept as it was" beside it means that the panel follows no window now.
5. **The last line** — the size of the page and whether it fits the journal. It names
   the first thing that does not, such as "12 mm too high for Nature"; hold the mouse
   over it to read all of them.

Make a figure
-------------

1. Open the images and spectra, and set colors, zoom and drawings in their windows.
2. **Graph > New Figure**. The panels stand as the windows lie on the screen. When the
   windows cover each other, athina fills the rows itself. It takes at most 8
   windows, those you used last.
3. Choose the journal and the width. athina remembers both.
4. **Drag** a panel to another place: beside another one, under it, or into a row of its
   own. The letters and all sizes follow. A blue line shows the place; where a panel
   has no room it cannot be dropped.
5. **Double-click a word** to type over it: a name of a curve, the title of an axis or of
   a color bar. ``_{...}``, ``^{...}`` and ``\mu`` make subscripts, superscripts and Greek
   letters, ``\b{...}`` and ``\red{...}`` bold and colored ones (:ref:`typed-codes`). When the data get another unit or become something else,
   your title stays, and the last line says what it was typed for.
6. **Double-click the numbers of an axis** for its range, ticks, decimals and frame, in the
   same dialog as in the window (:ref:`axis-dialog`). What you type here is for this panel
   only. When the axis comes to show something else, it is automatic again.

   When an image is turned, flipped or has its axes exchanged after its window was closed,
   its panel leaves out what was typed for its axes there, and with a turn or a flip also
   its text and shapes. The last line says so, also of a title you typed on the page.
7. **Export…** (⇧⌘E), then **Save**.

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - To
     - Do this
   * - Give a scale bar another length
     - Double-click it and type the length: ``2``, ``500 nm``
   * - Make the graphs of a row higher or lower
     - Drag the lower edge of the row
   * - Move a legend
     - Drag it
   * - Take a panel out
     - Click it, then ⌫
   * - Take back a step
     - ⌘Z
   * - Call off a drag
     - Esc before you let go
   * - Put the page on a slide
     - ⌘C copies it as a picture
   * - Give the figure a name
     - ⌘Y (**Window > Window Title…**)

What the page shows
-------------------

* **The same as the window**: colors, range, layer, zoom, drawings, the arrows of an
  arrow map, the axes of a graph with their titles and ticks, its frame, its legend and
  the style of its curves. The line of **Show as > Average Curve** is not drawn, and
  the last line says so.
* **An image with a length on both axes has a scale bar**: your own, or one of a round
  length in a corner where you drew nothing. Other images, such as band maps, have axes.
  An image whose pixels have no size gets no scale bar, and the last line says so.
* **A color bar** for images in color. When panels beside each other have the same
  colors, range and name, only the last one has it, and a name you type there is the
  name for all of them. When the data do not say what the values are, a gray "name?"
  stands there: double-click it. The files leave it out.
* **A curve calculated from others** (an expression, a line in the console) has "name?"
  too: athina does not know what a ratio or a difference is.
* **A graph shown as its derivative or its Fourier transform** has axis titles that say
  so.
* **All text has the size of the journal**, also text you drew on an image, and no line
  is thinner than 0.5 pt. Exponents are a little smaller. On a small image words that
  stand apart in the window can cover each other: the last line names them.
* **A graph drawn live from an image** (a z, line or XPS profile) is saved as a profile
  first, as its **Save** button does. The figure shows that profile. It does not follow
  the live graph when you move the region: to take the new numbers, untick the graph in
  **Panels ▾** and tick it again.

.. note::

   You zoom into a window only to look at something, and the figure follows? ⌘Z in the
   figure takes it back, and the panel is then kept as it was, also after you save and
   open the experiment. **Show Window** opens a window that looks as the panel does, and
   the panel follows that one.

The files
---------

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Format
     - For
   * - PDF
     - Most journals. Text and curves are vectors; the pixels of images stay sharp.
   * - SVG
     - To go on in a drawing program. Each panel is a group with its letter's name.
   * - TIFF, PNG
     - Pixels, at 300, 600 or 1200 dpi.

Each file is exactly as wide as the page says, so do not scale it in the manuscript: the
text and the scale bars are right at that size. It also says where each panel comes
from: dataset, layer, color range and the names of the source files. A pixel of a TIFF
or PNG that covers several pixels of an image is their mean.

athina asks before it replaces a file, and never writes onto one that data of the
experiment came from.

Later
-----

The experiment keeps its figures: **Graph > Figures** opens one again or deletes it, and
⌘K finds it by its name.

* **A closed figure keeps its look.** Its numbers follow the datasets: correct one, and
  the figure is up to date. After an export the last line says "(b) changed since the
  file of 23 Dec" when that has happened.
* **For new data** click a panel and choose another dataset in its list. The look, the
  place and your words stay. An image that was shown whole is shown whole again; of one
  you zoomed into, the page shows the same place, in µm or nm as the new image has it.
  Arrows of the old map become those of the new one, with the amplitude map that belongs
  to it.
* **When a dataset was removed**, its panel says so and keeps its place. Choose another
  one, or take the panel out; until then the figure cannot be exported.

.. _figure-journals:

Journals
--------

The list has the widths, text sizes and letters that the journals gave on
23 December 2026. Hold the mouse over the last line to read what a journal asks for.
Check its page before you submit: such rules change.

**Other…** adds an entry of your own, such as your thesis: a name, the width, the
greatest height, the size of the text and the letters. It stays in your list, for every
experiment. A figure keeps its own sizes when the list changes.
