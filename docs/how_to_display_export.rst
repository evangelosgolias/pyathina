Display, contrast, and export how-to
====================================

Opening and navigating images
-----------------------------

Open an image or stack from the Data Browser with the display action. The image
window is intentionally lightweight: it shows the active layer, optional stack
navigation, contrast controls, the physical axes when coordinate metadata are
available, and any active ROI or measurement annotations.

Useful display controls (``Auto``, ``µ±3σ``, ``Lock`` and the level fields
appear under the toolbar while ``Hist`` is on):

``Auto``
   Recalculate contrast from the currently visible image area. With ``Hist``
   on and a marquee drawn, the marquee area is used instead. The ROI is not
   used for contrast.

``µ±3σ``
   Set contrast to mean plus/minus three standard deviations. As with
   ``Auto``, a marquee limits the statistics while ``Hist`` is on.

``Hist``
   Show or hide the histogram/color-scale panel and, under the toolbar, the
   contrast controls. The button is highlighted while the histogram is shown.

``Lock``
   Appears only while the histogram panel is enabled. Check it to keep the
   current low/high histogram levels while changing layers or recalculating an
   interactive view.

``H_low`` and ``H_high``
   Set the histogram low and high levels numerically. The fields and histogram
   handles are linked, so editing either one updates the other.

``1:1`` (``1:1`` in a square)
   Lock the display so one X-axis unit and one Y-axis unit occupy the same
   screen length. This is useful for calibrated spatial images.

``Tight`` (``t`` in a filled square)
   Fit the plotted image tightly into the available graph area (zoomed in,
   the area shown). Toggle it when you want the window to behave more like a
   compact figure view.

Save graph (the disk icon before the ``Active`` badge)
   Keep the window as it is under a name: color table, zoom and pan,
   display range, layer, drawing, size and place. **Profiles > Saved Graphs**
   opens it again as it was (:ref:`saved-graphs`).

A new image window opens with square pixels and fitted to its image (when X
and Y have the same units and the image is at most 5 times longer than it is
wide), with ``1:1`` and ``Tight`` off so that resizing and zooming are not
constrained. An aspect ratio lock can be selected as the default in Preferences.

Application preferences
-----------------------

Open **Edit > Preferences...** (the application Preferences menu on macOS).
The pane groups persistent defaults into five tabs:

* **Display:** colormap, contrast range, automatic contrast updates, histogram
  visibility and aspect ratio. These affect newly opened image windows.
* **Plots:** how new graphs look and how profile windows start
  (:ref:`plot-defaults`).
* **Processing:** worker threads, interpolation and a memory budget. These
  affect the next calculation; current calculations retain their settings.
* **Workspace:** show the Operations Panel on startup, restore saved
  experiment windows when opening a project, the tabs of the Operations
  window (STXM and the 1D and 4D data processing panels are out unless
  chosen; a tab left out opens on its own from **Window > Panels**), how often
  :doc:`the scan list <scan_list>` looks for new scans, and check for updates
  when athina starts (:doc:`standalone_app`).
* **Saving:** autosave (:doc:`basics/saving`).

**Apply** saves changes without closing the pane. **Restore Defaults** resets
the controls; choose Apply or OK to save the reset. **Cancel** discards changes
made since the last Apply.

Right-click the color bar of an image window for its colormaps: pyqtgraph's
preset gradients, its local and CET maps, and matplotlib's, by family
(Sequential, Diverging, Cyclic, Qualitative, Miscellaneous and others).

Native experiments and named workplace layouts retain each image window's
colormap, contrast limits, contrast mode and display toggles. Saved project
appearance takes precedence over application defaults. Numerical image values
are unaffected by these settings.

.. _plot-defaults:

Plot defaults
-------------

.. figure:: _static/manual/preferences-plots.png
   :alt: The Plots tab in Preferences.
   :width: 500px

   **Edit > Preferences... > Plots**: defaults for new graphs. Open graphs
   keep their own settings.

1. **Keep plot backgrounds white (for figures)** — white graphs in the dark
   appearance too. **Off by default.**
2. **Grid lines** — **on by default.**
3. **Legend** — shown once a graph has a second curve (Compare, appended
   curves). **Off by default.**
4. **Curve** — color, width, line and markers of new curves, drawn in the
   preview below. **Text color, 4 px, solid, no markers by default.** *Text
   color* leaves each curve its own color (the text color, or for a saved
   profile the color of its mark on the image); **Other color…** gives every
   new curve one color. **Style ▸ Save default** in a profile window sets
   the same default, with a color only if you chose one for that curve.
5. **Point trace on at start** — in line, XPS and plane profiles
   (:ref:`point-trace`); the **Point trace** button in each window still turns
   it on and off. **On by default.**
6. **Z-profile statistic** — what a z-profile takes of its ROI, layer by layer,
   as in the **Profilers** panel; an open z-profile changes with it. **Mean
   value by default.**
7. **Line profile width** — the width new line, XPS and plane profiles sample
   across their line; an open one keeps its own. **1 px by default.**
8. **Restore plot defaults** — this tab back to athina's defaults
   (**Restore Defaults** resets every tab); **OK** or **Apply** keeps it.

.. _export-graphics:

Export graphics: figures for publications
-----------------------------------------

**⇧⌘E** (Ctrl+Shift+E on Windows and Linux), **File > Export > Graphics…**
or right-click the image > **Export graphics…** saves the active image
window as a figure, as Igor's Save Graphics does: at the size and the
resolution you choose, whatever the size of the window on screen. The
figure shows the image as the window does (the area zoomed to, contrast,
colormap, drawings and annotations, :ref:`drawing`) with its axes. The
window is laid out again at the export size, so text keeps its size in
points; a color wheel and the arrows of an arrow map keep their share of the
image, as in the window, and a scale bar's label stays inside the image. What is
pinned to the window over the image keeps its place over it, also when the window
shows empty space beside the image, which a figure leaves out.

.. figure:: _static/manual/export-graphics.png
   :alt: The Export graphics dialog for a close-up of an image.
   :width: 520px

   Export graphics: a close-up, 8 cm wide at 300 dpi.

1. **Format** — PNG, TIFF and JPEG are pictures of pixels at the resolution
   below; one that covers several pixels of the image is their mean. PDF and SVG keep text and lines as vectors and hold the image's
   pixels in view, enlarged without smoothing to at least that resolution,
   so they stay sharp in every viewer, Preview included.
2. **Size** — width and height in cm, inches or points; **Same as window**
   takes the window's size.
3. **Square pixels** — the height follows the width: the plot takes the
   shape of the part of the image in view, so the pixels stay square and
   no empty space is left beside the image. Untick it to give the height
   yourself. It starts ticked when x and y have the same units.
4. **Resolution** — pixels per inch: 300 to 600 dpi for print, 72 for the
   screen; type any other value.
5. **Text size** — of the axis labels and numbers, in points (8 pt at
   first), or as in the window.
6. **Output** — the figure's size, and the pixels of a PNG, TIFF or JPEG.

**Image and axes only** leaves the histogram out. The axis lines and ticks
are 1 pt wide and lie on the edge of the image, as in Igor. The dialog
offers your last choices again and starts in the folder of your last
export, where a file name typed alone goes too. athina asks before it
replaces a file, and never writes onto one that data of the experiment were
loaded from. PNG and TIFF files record their
resolution and where the figure
comes from (dataset, layer, source file); PDF and SVG files carry the
window's title: the dataset's name, or your own (:ref:`window-title`) with
the dataset's name added.

For several images and graphs on one page, with letters, see :ref:`figure-page`.

For slides, ``Copy`` (⌘C, below) is quicker: the window as you see it. The
``File > Export > Image/stack...`` command exports the dataset's values
instead (:ref:`below <saving-dataset-values>`).

Copying figures to other applications
-------------------------------------

Press ``Cmd+C`` (macOS) or ``Ctrl+C`` (Windows/Linux) in any graph or image
window to copy the figure, with its axes, to the clipboard, ready to paste
into PowerPoint or another application. When a window shows several graphs,
the one under the mouse pointer is copied. Figures are rendered at least
1600 px wide. In text fields the shortcut copies selected text as usual.

The axis lines of an image lie on the image's edge, as in Igor's image
plots, so a copy shows no gap between the axes and the image, however
small the window.

.. _saving-dataset-values:

Saving dataset values
---------------------

Use ``File > Export > Image/stack...`` when you need numerical dataset values instead
of a rendered figure. This route is better for data exchange or downstream
processing:

* single images can be exported as common image files;
* stacks can be exported as multi-image TIFF, multi-page PDF, animated GIF, or
  animated WebP;
* TIFF keeps numerical values, coordinates, and metadata, and athina reads
  them back when the file is loaded again;
* the other formats show the image as its window does, also when x or y is
  stored from high to low, and receive a JSON sidecar with metadata, its
  coordinates in the picture's order (TIFF keeps the stored order);
* a file that is there is replaced only after a question, and never one that
  data of the experiment were loaded from: for data from ``scan.tiff`` athina
  suggests ``scan_export.tiff``;
* complex datasets export the part their window shows (magnitude, real or
  imaginary part, or phase), which the metadata records; experiment files
  keep the complex values, and **Profile as TXT…** writes a complex curve's
  real and imaginary parts as two columns.

RGB and grayscale conversion
----------------------------

RGB/RGBA TIFF, PNG, JPEG and GIF images loaded into athina are converted to
a scalar luminance image for normal PEEM-style processing. The conversion uses standard Rec.709
luma weights so color channels become a false-scale grayscale intensity image.
Scalar three-layer TIFF stacks are still treated as stacks, not RGB, when the
file layout is not a color image.

**Image > Color** has explicit conversions:

``RGB → Gray``
   Convert a legacy three-layer RGB or four-layer RGBA stack into one
   luminance image.

``Gray → RGB``
   Render a scalar image through a false-color map for visual export or
   communication. This is a display/format conversion rather than a new
   physical signal.

Linked views
------------

The Explore Images panel can link two display windows with matching X/Y units.
After ``Linked view`` is enabled, panning or zooming either image applies the
same calibrated view range to the other. Holding Shift while moving over an
image shows a hollow marker at the corresponding physical position in the
linked window. The badge at the right end of the toolbar shows the link:
**Active/L** on the active window of the pair, **L** on the other.
