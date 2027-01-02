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
   display range, layer, drawing, size and place. **Graph > Saved Graphs**
   opens it again as it was (:ref:`saved-graphs`). The window of a saved
   profile has the button too, for its graph with all curves.

A new image window opens with square pixels and fitted to its image (when X
and Y have the same units and the image is at most 5 times longer than it is
wide), with ``1:1`` and ``Tight`` off so that resizing and zooming are not
constrained. An aspect ratio lock can be selected as the default in Preferences.

Application preferences
-----------------------

Open **Edit > Preferences...** (the application Preferences menu on macOS).
The pane groups persistent defaults into seven tabs:

* **General:** check for updates when athina starts, and which versions, stable
  or experimental (:doc:`standalone_app`).
* **Display:** colormap, contrast range, automatic contrast updates, histogram
  visibility and aspect ratio. These affect newly opened image windows.
* **Plots:** how new graphs look and how profile windows start
  (:ref:`plot-defaults`).
* **Processing:** worker threads, interpolation and a memory budget. These
  affect the next calculation; current calculations retain their settings.
* **Workspace:** show the Operations Panel on startup, restore saved
  experiment windows when opening a project, the tabs of the Operations
  window (STXM and the 1D and 4D data processing panels are out unless
  chosen; a tab left out opens on its own from **Window > Panels**).
* **Scan List:** how often :doc:`the scan list <scan_list>` looks for new scans,
  and what the files of your scans are called (:ref:`scan-names`).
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
2. **Grid lines** — in place of the ticks inside the axes. **Off by default.**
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
image, as in the window. What is
pinned to the window over the image keeps its place over it, also when the window
shows empty space beside the image, which a figure leaves out. Text, a scale bar,
a color wheel or the label of a distance or an angle that would be cut off at the
image's edge moves inside.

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
   first), or as in the window. Font, color and style are always as in the
   window (:ref:`text-window`).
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
  animated WebP (these two hold layers in a row that look alike as one frame,
  and athina says so after the export);
* TIFF keeps numerical values, coordinates, and metadata, and athina reads
  them back when the file is loaded again;
* the other formats write a gray picture, black at the smallest value and white
  at the largest (of a stack, over all its layers). A map of directions, such as
  that of the magnetization, gets the colors in which its window opens instead.
  The picture lies as in the window,
  also when x or y is stored from high to low. For the colors and the display
  range of the window use :ref:`Export > Graphics… <export-graphics>`. A JSON
  sidecar holds the metadata, its coordinates in the picture's order (TIFF
  keeps the stored order);
* a file that is there is replaced only after a question, and never one that
  data of the experiment were loaded from: for data from ``scan.tiff`` athina
  suggests ``scan_export.tiff``. A picture and its JSON file go together: the
  question for the picture is for both, and athina asks for a JSON file that
  has lost its picture. When one of the two cannot be written, both stay as
  they were;
* complex datasets export the part their window shows (magnitude, real or
  imaginary part, or phase), which the metadata records; experiment files
  keep the complex values, and **Export Profiles…** writes a complex curve's
  real and imaginary parts as two columns.

.. _export-profiles:

Export profiles: 1D data as text
--------------------------------

**File > Export > Export Profiles…** writes saved profiles, spectra and other 1D
datasets as text, one or several at a time. It starts with the 1D datasets selected in
the Data Browser; with none selected, with the curves of the graph in front. **Export
Profiles…** is also in the right-click menu of the Data Browser, and in that of a graph,
where it takes the curves of that graph.

1. Tick the datasets to write, and drag them into the order you want. From the Data
   Browser they have their own names, from a graph those of its legend, in its order (``Fe_{2}O_{3}``
   becomes ``Fe2O3``). A second dataset of the same name gets a number: ``Fe_2``.
2. Choose how they are written:

   * **One file, one x column for all**: x, and a column for each dataset. All need the
     same x values, up to the rounding of a text file or of single precision, in the same
     unit. athina names the first dataset that has others and writes nothing: it never
     interpolates.
   * **One file, x and y for each dataset**: the x columns are called after their dataset,
     ``Fe_clean: Energy (eV)``. Shorter datasets end with empty cells.
   * **A file for each dataset, with its own name**. Signs that a file name cannot have,
     such as ``/``, become ``_``, and names that are alike on a Mac and on Windows
     (``Fe`` and ``FE``) get a number. The line at the bottom says so.

3. **CSV (comma) in place of TXT (tab)**, **Names in the first line**, **Units with the
   names** and **Metadata, in lines with # above** change what is in the file. The preview
   shows its first lines.
4. Type the **File name**, choose the folder with **Change…**, and press **Export**.

* All digits are written: read back, the numbers are the same. A column such as 978 and
  1.125 gets a zero more, ``1.1250``, as nothing else would say that it is not 1125.
* The **values are those of the datasets**, in their own units, whatever a graph draws of
  them. A profile that you draw on an image is a dataset after **Save**; until then it is
  left out, as is the curve of **Compare**, and the window says so.
* Of **complex** values the real and imaginary parts are two columns, ``wave.real`` and
  ``wave.imag``. A missing value is ``nan``, infinity ``inf``.
* The names and units come back when athina loads the file (:doc:`file_formats`). For this
  a name without units that ends with a bracket, and one that is a number, has an empty
  bracket behind it: ``Fe (20 min) ()``, ``300 ()``. Keep the names in files with x and y
  for each dataset: without them nobody can tell which columns are x.
* athina asks once before it replaces files. Either all files are written or none, and never
  one that data of the experiment were loaded from.

In the console and in macros, ``Export(w, "Fe.txt")`` writes one spectrum with its metadata,
``Export(w, "Fe.csv")`` with its name and units alone.

RGB and grayscale conversion
----------------------------

RGB/RGBA TIFF, PNG, JPEG and GIF images loaded into athina are converted to
a scalar luminance image for normal PEEM-style processing. The conversion uses standard Rec.709
luma weights so color channels become a false-scale grayscale intensity image.
Three or four images that a Python script saved in one TIFF file are a stack,
also where ``tifffile`` (or ``scikit-image``) marked them as RGB. If the layers
of a stack are the red, green and blue of a picture, use **RGB → Gray**:

**Image > Convert** has explicit conversions:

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
same calibrated view range to the other. The layers go together too, by their
number: layer 5 of one stack with layer 5 of the other, whatever their energies
are. Holding Shift while moving over an
image shows a hollow marker at the corresponding physical position in the
linked window. The badge at the right end of the toolbar shows the link:
**Active/L** on the active window of the pair, **L** on the other.

.. _overlay:

Overlay: two images on each other
---------------------------------

**Graph > Overlay**, or **Overlay** in the Explore tab, lays two images on each
other: two edges, two layers of one stack, an image before and after a step.
The first two images selected in the Data Browser are filled in, else the image
in front. Nothing in this window changes a dataset or its contrast.

.. figure:: _static/manual/overlay.png
   :alt: The Overlay window: a line divides the first image from the second.
   :width: 480px

   (1) the two images, (2) the ways to compare them, (3) the slider, (4) moving
   the second image, (5) saving it moved.

**First** and **Second** take any image dataset. Of a stack you see the layer
that its own window shows, or layer 0 when it has no window, and a small box
beside the name chooses another. The button with two arrows exchanges the two.
Each image has the contrast of its own window, or an automatic one when it has
no window. Of complex values you see the amplitude.

* **Fade**: the slider mixes the two, First at its left end, Second at its
  right end.
* **Wipe**: First on the left of a line, Second on its right. Drag the line.
* **Blink**: the two change places about twice a second; the slider sets the
  speed. **Space** stops this, and each Space changes them once. Click
  **Blink** to start it again.
* **Difference**: First minus Second, white where they are equal, red where
  First is higher, blue where Second is. The slider sets the contrast; the
  number beside it is the difference that has the full color.

In all of them **←** and **→** move the slider (with Shift: ten steps), and
Space starts Blink. **Colors: Red / cyan** shows First in red and Second in
cyan. In Fade, with the slider in the middle, what both have in common is then
gray.

**How the difference is made.** The line under the image says it. Two images
of light are each divided by their own mean over the area they share, so
another exposure or flux makes no difference. Two images with values on both
sides of zero, as two XMCD images, are subtracted as they are. Angles are
subtracted the short way round. For an image of light and one of another kind,
the mean of each is subtracted first, and the result divided by its standard
deviation. With different pixel sizes the coarser image is interpolated to the
finer pixels.

**How they lie on each other.** By their axes when both have the same unit, or
two units of length (µm and nm are converted); else pixel on pixel. The line
under the image says which, and says when they do not overlap.

**Move second.** Type the shift in pixels of the second image, hold Shift and
drag on the image, or use Alt (⌥) and the arrow keys (with Shift: ten pixels).
**Align** measures the shift from where the image is now, on the edges in both
images, so a domain may be bright in one and dark in the other. When it finds
no shift that is sure, nothing moves and the window says so. If the images are
far apart, move the second one near its place first. **Reset** puts it back.

**Save Moved** saves the second dataset, moved by this shift, as a new dataset
beside it; a stack with all its layers, 4D data with all chunks. A shift of
whole pixels keeps the values as they are. Parts of a pixel are interpolated as
**Preferences** say; maps of angles take the nearest pixel, because a mean of
two angles can be wrong, and so do maps of numbered particles or domains. Pixels of
an uneven axis (energies with finer steps at an edge) cannot all move by one length:
nothing is saved then, and the window says so. **Resample** the image to another number
of pixels first, which gives even steps. The rows and columns that come in at a border repeat the
values of the border. The step in the history is the one of ``Shift`` in the
console, so **Window > Scripts > From History** writes it, and **Apply saved** in the
Drift tab moves another stack by the same shift.

.. _stitch-images:

Stitch Images: one large map of neighbouring regions
----------------------------------------------------

**Image > Stitch Images**, or **Stitch Images** in the Explore tab, joins images
of neighbouring regions into one map. Select the images in the Data Browser
first, two or more, or one stack whose layers are the pieces. Of a piece that is
itself a stack you get the layer that its window shows.

.. figure:: _static/manual/stitch-images.png
   :alt: The Stitch Images window: six pieces with numbers and frames, the fifth one selected.
   :width: 640px

   (1) the pieces, (2) their places, (3) brightness and overlap, (4) another set
   with the same places, (5) how well the overlaps agree, (6) the three views.

All pieces need pixels of one size and axes of one unit; without any unit they
lie pixel by pixel. When their axes say different places, as those of stage
positions do, the pieces begin there. Else they begin side by side, in the order
of their names.

**Place All** finds the places. It compares every two pieces at every shift, on
reduced images first and then on the images themselves, and takes a match only
when it is far better than chance and better than the best wrong place. Then all
places follow together. Let the pieces overlap by 15 % or more; 5 % can be
enough when the overlap shows many details, and a weak contrast needs a third.
Uneven light and the pixel pattern of the camera stand still in every image and
do not pull the pieces onto each other.
Four things to know:

* A piece that matches no other one stays where it is, and the line below the
  table names it in orange.
* In a pattern that repeats, such as a field of equal squares, many places fit
  equally well. Such pieces are not placed: drag them near their place and use
  **Snap This**.
* A few round flakes on an empty ground can fit others by chance. Look at the
  overlaps of such images yourself, best in the view **Difference**.
* Two pieces that lie on each other nearly completely are not matched: there
  only the camera could be the same. If you put them there by hand, the line
  below the table is orange.

**By hand.** Your eye is often better. In the view **Pieces**, drag a piece, or
use the arrow keys (with Shift: ten pixels), or double-click its x or y in the
table and type a number, in pixels. The selected piece lies on top and is half
transparent; the slider sets how much. **Snap This** puts it on its best place
near where it lies. A piece with a tick in **Pin** stays where it is in Place
All. Without the tick beside its name a piece is left out. **Undo** and
**Redo** take all of this back and forth.

**The line below the table** says how well the overlaps agree, in pixels, and
which piece fits least. It is orange when an overlap is off by more than one
pixel, when two pieces do not match where they lie, when a piece hangs on no
other one, and when uneven light makes the factors unsafe. Look at these pieces before you use the map.

**Brightness**

* **One factor for each piece** makes all overlaps equally bright, all pieces
  together. The product of the factors is 1, so the map is as bright as the
  pieces are. The table shows the factors.
* **Factor and offset** fits the contrast, too, for a background that differs.
* **As measured** changes nothing.

Correct the light first (**Normalise By Image**). Uneven light looks like a
factor in every overlap, and these factors add up from piece to piece: a slope
over the whole map that the sample does not have. The window says so when the
overlaps show it. A beam that is one-sided in all images cannot always be seen
in this way, so look at the factors: do they rise along the map?

Values around zero, as in XMCD images, take no factor. They stay as measured,
or get **One offset for each piece**, which moves the zero of each piece by what
the table shows. Maps of angles are always taken as measured.

**Overlap**

* **Soft blend**: each piece counts less towards its edge, so no seam shows.
* **Sharp seam**: each pixel comes from the piece whose edge is farthest away,
  from its nearest pixel. The map then has only values that were measured
  (times the factor), and nothing is blurred.
* **Mean**: all pieces count the same.

In Soft blend and Mean, places with parts of a pixel are interpolated as
**Preferences** say; type whole numbers to avoid it. Angles take the nearest
pixel, with a sharp seam or the **Mean of directions**; opposite directions
cancel, and have none (NaN). Pixels outside all
pieces have no value (NaN). When all pieces have the same dark surroundings, a
round field of view, **Leave out the dark rim** appears, ticked.

**The views.** **Stitched** is the map as it will be saved. **Difference** shows
only the overlaps, the piece with the lower number minus the other one, in blue,
white and red. Edges that are red on one side and blue on the other mean that a
piece is not yet in its place. Large pieces are drawn with fewer pixels, so that
they follow the mouse.

**Same places for** stitches another set with exactly the same places, for
example the images of the other helicity: a stack with as many layers as there
are pieces, or datasets that you select in the Data Browser while the window is
open, as many as pieces, in the order of their names. When the pieces are stacks,
**Every layer of the pieces** makes the map a stack; of pieces scanned in opposite
directions, layers of the same energy come together; the status bar says
so when pieces were scanned at other energies. The other set needs pixels
of the same size. If the sample drifted between the two sets, correct that first,
piece by piece: the places are the same, so a drift stays in the maps.
**Its factors** is then a choice:

* **The same as above**: in each piece the ratio of the two sets stays as it was
  measured. An XMCD image of the two maps then has the values that XMCD images of
  the pieces have. This is the normal choice. If the light changed from piece to
  piece in another way than in the first set, the XMCD image has steps at the
  seams; the window then says how large they are.
* **Its own, from its overlaps**: takes such steps away. The line below says how
  much this can change an XMCD image.

**Save Image** saves the map as a new dataset with the axes of the first piece,
and that of the other set beside it. The history has the pieces, places, factors
and choices, so **Window > Scripts > From History** writes it as ``Stitch`` of the console.
Select a saved map and open Stitch Images again to go on with its pieces from
where they lay; the brightness is then worked out again.
