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
7. **Save graph** — the disk icon before the **Active** badge: keeps the
   window as it is, to open it again later from **Graph > Saved Graphs**
   (:ref:`below <saved-graphs>`).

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
     - Pan. Started on a line or a polygon, Option-drag turns that instead.
   * - Scroll / Shift-scroll
     - Change layer / zoom.
   * - ← / → (⇧ for 10)
     - Previous / next layer.
   * - ↑ / ↓ (⇧ for 10)
     - Next / previous chunk of 4D data.
   * - Double-click empty space, or ⌘A
     - Autoscale (fit the image). The **A** button that appears in the top-left
       corner does the same.
   * - Double-click the numbers of an axis
     - Its range, ticks and decimals (:ref:`image-axes`). Double-click
       its title to type over it. Right-click > **Text…** for font, size and
       color (:ref:`text-window`).
   * - ⌘Z
     - Previous view (zooms, pans and autoscales are remembered).
   * - Right-click
     - Autoscale, Previous view, **Save current view** (the visible part as a
       new image ``<name>_view``, all layers), Apply saved ROI,
       **Drawing tools** and **Clear drawings** (:ref:`below <drawing>`), **Show source data** (the
       Data Browser comes to the front with the image's dataset selected,
       the folders on the way to it opened), **Export graphics…**
       (:ref:`export-graphics`), the two remove items
       (:ref:`below <remove-from-window>`), then pyqtgraph's view options.
   * - ⌘T
     - The drawing tools: text, arrows and shapes on the image or a graph.
   * - ⌘I
     - Cursors A to D: read values and distances (:ref:`below <cursor-a>`).
   * - ⌘W
     - **Window > Close Window**: closes the window; its data stay.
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
* **ROI stats** — Igor-style statistics of the region on this layer. **V_sem** is
  V_sdev/√V_npnts, as in Igor: the error of the mean if the pixels were independent. (One pixel alone has neither.)
  Camera pixels share light with their neighbours, so the true error is about 1.5 to 3
  times larger, and more after smoothing. The safest error bar is the scatter of the
  same region's mean over repeated images.
  All of them are of the plain numbers, as in Igor. In a map of angles an axis at 91°
  is stored as −89°; where a region has angles on both sides of that fold, the report
  says so and gives the mean and the spread of the angles below (**As angles**).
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
Profilers **ROI Draw** buttons) offer **Z-profile** and **Remove ROI**.

Zooming never changes the ROI, and the ROI never changes the contrast. With
a marquee on the image, **FFT** (⇧F) transforms the marked region only.

.. _cursor-a:

Cursors A to D: reading values and distances (⌘I)
-------------------------------------------------

.. figure:: ../_static/manual/cursor-a.png
   :alt: Cursors A and B on an image and the strip under the image.
   :width: 560px

   Cursors A and B, and the strip that reads them: the place and value of
   each (1), the differences of the pair (2) and the letters that are not on
   the image (3).

Like Igor's **Show Info**, **⌘I** puts cursor A in the middle of the view and a
strip under the image that reads it: its **x** and **y**, the **value** there,
the pixel's column and row (**p** and **q**, from 0) and, in a stack, the
layer. Drag the cursor: it snaps to the pixel centres. **⌥** with the arrow keys
moves the cursor you used last by a pixel (⇧: ten), while ←/→ keep stepping
through the layers, so you can follow one pixel through a stack.

* **More cursors**: drag the letters **B**, **C** and **D** from the strip onto the
  image, or click one to put it in the middle of what is shown. Drag a cursor
  off the image (it turns pale there) to remove it. ⌘I again, or the strip's **×**, hides the strip
  and all cursors.
* **Type x or y** in the strip and press ↵: the cursor goes to the nearest
  pixel, and the field shows that pixel's place. A place outside the image is
  set to its edge, and athina says so. Esc puts the old number back.
* **Differences**: when both cursors of a pair (A and B, or C and D) are on the
  image, the strip shows **Δx** and **Δy**, from the first to the second, and their
  **distance**: along the axes when x and y have the same unit, and always
  in pixels.
* **Both of a pair at once**: hold **⇧** when you press the mouse button on a cursor and
  drag it. Both cursors move by the same whole number of pixels. They stop
  where one reaches the edge of the image, and ⇧-drag never removes a cursor.
* **Look**: right-click a cursor (its cross, its letter, or a line of a
  crosshair), or its colored letter in the strip. Choose **Cross** or
  **Crosshair** (thin lines over the whole image), the **Size**, **Show letters**, and
  the **Color** of each cursor. Shape, size and letters count for the pair. New
  image windows begin with what you chose last; open ones keep theirs.

Exported and copied pictures show the cursors. They are not kept with saved
graphs, experiments or a duplicated graph. When the image changes (another layer,
a crop, a new scale) each cursor stays at its p and q and reads the new image.

The strip never makes the window wider. When the window is too narrow, it
leaves out the layer, then p and q, then the differences. Right-click a line
of the strip > **Copy line** for all of it with seven digits, with the
differences too when they have no room; its tooltip shows the same.

On the plane profile and in the three views of the Slice viewer, ⌘I shows
cursor A alone, a green circle with dashed lines (:doc:`plane_profile`,
:doc:`slice_viewer`). In the Data Browser ⌘I keeps showing the metadata.

.. rst-class:: clearfix

.. _cursors-on-graphs:

Cursors A to D on graphs of curves (⌘I)
---------------------------------------

The graphs of line, Z, time, XPS and saved profiles have the same four cursors,
with the same strip, letters, **×** and right-click menu. Each is on a curve or free:

* **On a curve** (at first): the cursor sits on a point of the curve you pick in
  the list beside its letter. Type **x** to go to the nearest point; the strip shows
  **y** and the number of the point, from 0. When you drag, the cursor takes the
  point at the x of the mouse; on a loop, the one of the two ways that is nearer.
  It stays on the curve where the drag began. It goes to another one only when the
  mouse is on or close to that line and away from its own. A letter dropped on the
  graph takes the nearest curve.
* **Free**: choose **Free**, the last entry of the list, or right-click the
  cursor > **Free A**. It goes anywhere in the graph and reads the axes there.
  Type x and y, or drag it. A free cursor keeps its place in the window: when
  you zoom or change the axes, its x and y change, not its place. A typed number
  outside the axes puts it at the edge, and athina says so.
* **Arrow keys**: ← and → move the cursor you used last by a point (⇧: ten). A
  free one moves by a pixel of the screen, with ↑ and ↓ too.
* **Differences**: **Δx** and **Δy** of A and B, and of C and D, from the first to the
  second, also between two curves or between a curve and a free cursor.
  Example: A on a peak and B free on the background below it give the height
  of the peak.
* **Both of a pair at once**: ⇧-drag one of them. Free cursors move by the same way on
  the screen. Cursors on curves move along x only and keep the Δx from the start
  of the drag (on a log axis, the factor) as far as the points allow: each goes to the
  point of its own curve nearest to that x. Where the points are uneven, or recorded
  energies go up and down a little, Δx can change by a part of a step. Both stop where
  one reaches the end of its curve or, when free, the edge of the graph. ⇧-drag never
  removes a cursor.

**A cursor keeps its curve and its point.** While the curve is hidden or empty, or too
short for the point, the cursor has no mark and the strip says why, for example
*Curve hidden*. When the curve is back, the cursor is back at its point. Only when a
curve is removed from the graph does its cursor go too, and athina says so. With
**Fourier Transform (FFT)** or **Y Against Y′** the x axis shows another quantity: the cursor
has a place of its own there, at first in the middle, and returns to the old place when
you switch it off.

**Two y axes.** The curve of **Compare**, and those that you moved there, have the axis on the right. A cursor
on it reads that axis. The strip then writes *y (left)* or *y (right)*; a free cursor
reads the left axis. Between the two axes there is no Δy, only Δx. In the same way
there is no Δx between a curve over nm and one over eV: the strip says *other unit*,
and the tooltip gives the reason. athina converts no units here.

Points without a value (NaN), or with a value that a log axis cannot show,
are left out when you drag. A cursor on a curve reads its data, also where
the curve is drawn moved or multiplied (:ref:`move-a-curve`); with a derivative or an FFT of
**Show as** it reads that. x has enough digits to
tell a point from the next one. In a narrow window a field shows fewer digits, always
with the exponent; click in it for the whole number. New graphs begin with
the look you chose last on a graph; images have a look of their own.

.. _measuring:

Measuring distances and angles
------------------------------

**I** (**Graph > Measure Distances**, or **Measure distances** in the Explore
panel) opens the panel **Image measurements** and puts a red cursor 1 and a
blue cursor 2 on the image in front. Drag them, or type their x and y; ⇧-drag
moves both. **Distance and angle** adds a third cursor, the corner of the
angle. Each image window has its own cursors, panel and scale. Closing the
panel takes the cursors away.

The table gives the **Distance**, **Δx** and **Δy**, in up to three columns:

* **Pixels** counts pixels.
* **Axes** is along the axes, in their unit. It is left out when the axes
  count the pixels.
* **Scaled** is by the scale you set. It is left out without one. With
  **Reciprocal** and no scale, the column is **1/distance**: in nm⁻¹ on an
  image in nm, and in nm on an FFT or a diffraction pattern in 1/nm.
  **With 2π** makes it 2π/distance.

**Δ value** is the value under cursor 2 minus the value under cursor 1. Numbers are
shown with 7 digits; right-click one for **Copy**, with all digits, or
**Copy All**.

**Set a scale.** Put the cursors on a distance you know, choose **Real** or
**Reciprocal** (the one in blue is on), type the number after **This
distance is**, and press **Set scale**. With v for the number you typed and
d₀ for the distance between the cursors then, a distance d reads

* **Real**: v · d/d₀. Twice as far is twice as much.
* **Reciprocal**: v · d₀/d. Twice as far is half as much, as in a diffraction
  pattern: a spot known to belong to rows 2.72 Å apart gives the spacings of the
  others. Δx and Δy go by the same formula; one of 0 has no such value and
  shows a dash. Type a number that has its 2π in it already, if you want one:
  **With 2π** is for 1/distance only.

Scaled numbers have no unit: they are in the unit of the number you typed.
d and d₀ are distances along the axes, so a scale holds on uneven axes too.
The kind of a scale stays as it was set; press **Remove scale** to set
another kind. **Show scale** draws a dashed line where the scale was set,
with its number. A scale belongs to the image window and goes with it; the
marks you made with it keep their values, in experiments too.

With x in µm and y in nm, the distance and the angle are of both in µm. Where
the units do not convert (a band map in deg and eV), only a level or upright
line has a distance, in the unit of its axis; else the table and the mark
give Δx and Δy, and there is no angle.

**Marks.** **Mark distance** and **Mark angle** keep what you measured on
the image, on the layer shown. **Undo** takes the last mark away and **Clear** all
of them, on all layers. **Edit…** opens the drawing tools, where marks are moved and
named (:ref:`drawing`).

With a plane profile in front, **I** measures on it, in the panel of its
image. It has the axes and the scale, but no marks.

.. _drawing:

Drawing on the image
--------------------

.. figure:: ../_static/manual/drawing-tools.png
   :alt: The drawing tools panel.
   :align: right
   :width: 170px

**⌘T**, or right-click the image > **Drawing tools**, opens a small panel
for text, lines, arrows, rectangles, ellipses and polygons over the image,
and for its keys: a scale bar and a color wheel. While it is open the mouse
draws; **Done** (or ⌘T again) gives the mouse back to the image. The panel
works on the window in front, says its name, and follows you when you click
another one. It draws on graphs too (:ref:`drawing-on-graphs`).

1. **Tools** — select; text (click, then type; ``_{…}``, ``\mu``, ``\b{…}``
   and the other :ref:`codes <typed-codes>` work); line and arrow (drag, ⇧ for
   45° steps); rectangle and ellipse (drag, ⇧ for squares and circles);
   polygon (click the corners; double-click, ↵ or a click on the first
   corner finishes, Esc cancels).
2. **Scale bar…** and **Color wheel…** — a scale bar at the bottom right or
   a color wheel at the top right of the visible image (see below).
3. **Style** — line color, width and dash; **Fill** color and opacity (for
   text: a box behind it); arrow **Heads**; **Text** font and size, and
   **B**, **I**, **U** and **S** for bold, italic, underline and
   strikethrough. They
   change the selected objects and the next ones you draw; what does not
   apply to the selection is greyed out.
4. **Pin to** — **Image**: the object stays on its feature when you zoom or
   pan (labels, arrows). **Window**: it keeps its place in the window
   (titles, keys).
5. **Arrange** — bring to front, send to back, duplicate, delete, undo and
   redo.
6. **Clear all** — removes everything drawn on the image, the scale bar,
   color wheel and the measurement marks of the layer shown too, and hides
   the saved profiles' marks. ⌘Z brings it back. Right-click the image >
   **Clear drawings** does the same without the panel (gray when nothing is
   drawn); ⌘T, then ⌘Z brings it back.

With the select tool, click an object to select it (⇧-click adds more),
drag it to move it, drag a handle to resize it, or drag on empty space to
select several. Double-click a text to change it; right-click an object for
its menu. ⌫ deletes, the arrow keys move the selection by a pixel (⇧: 10),
⌘A selects every object, ⌘Z and ⇧⌘Z undo and redo.

.. figure:: ../_static/manual/drawing.png
   :alt: An image with a label, an arrow and shapes drawn on it.
   :width: 520px

   Text, an arrow, an ellipse and a polygon pinned to the image, a distance
   and an angle mark, a saved z-profile's mark (top right), and a scale bar
   pinned to the window; the selected ellipse shows its handles.

**Scale bar.** Its length is in X-axis units (asked when you add it, e.g.
``5`` for 5 µm) and its label shows them. It keeps its place in the window
and gets longer or shorter on screen as you zoom, growing away from the
nearest edge. Drag it to move it. Drag one of its ends for another length:
the other end stays, and the length snaps to 1, 2 or 5 times a power of
ten. Double-click it, or right-click > **Edit length…**, to type one. Line
color and width style the bar; fill, font, text size and **B**, **I**, **U**, **S** style the label.

**Measurement marks.** **Mark distance** and **Mark angle** in the panel **Image
measurements** (:ref:`measuring`) keep a measurement on the image as a mark: a line
with its value above it (``D = 5 µm``, ``R = …`` in reciprocal space), or two
arms with a small arc and the angle beside the corner. Marks are drawing
objects: with the drawing tools open (**Edit…** in that panel opens
them) drag a mark to move it, drag one of its ends (or the corner) and the
value follows; ⇧ keeps a distance at 45° steps. Double-click a mark, or
right-click > **Edit label…**, to put your own name before the value in
place of D or R. Style changes the line and text color, width, dash, text
size and the box behind the label. A mark belongs to the layer of the stack
it was made on and shows only there; it always stays pinned to the image.
⌘Z brings back a deleted mark.

**Saved-profile marks.** A saved z, line, plane or XPS profile is marked
where it was measured, in the profile's color (the first one saved from any
image is red, the next one blue, ...; a removed one frees its color), with a short tag
(``zprof``, ``lprof_0``, …): the area of a z-profile, or the line of the
others with its blue start, red end and the band it averaged (an XPS
profile adds its Low KE, STV and High KE energies). These marks are drawing
objects that stay where the profile was measured: they cannot be moved or
resized. Select one to change its color (the profile's curve takes it
too), width, dash, text size and the box behind the tag; double-click it,
or right-click > **Edit label…**, for a tag of your own (empty brings back
the profile's name). ⌫ or **Clear all** hides a mark, as **On image** in
the saved profile's window does; ⌘Z or **On image** shows it again. A mark
shows on every layer and in every window of the image, also after the image
is closed and shown again; an XPS profile is saved with its mark hidden.
A step that moves the pixels (Rotate Image, Rotate by FoVRot, and in the
console flips or rows taken out) takes the marks off the image, as they would
lie on other pixels; the status bar says so, and **On image** stays off.
**Restore from backup**, or **Undo** in the console, brings them back.
What is made of a saved profile (a duplicate, a result of the console or of
an image operation) starts with its mark hidden too.

**Color wheel.** A key for maps of angles: the colormap folded around a
circle. It asks for the first and last value, one turn of the colormap (at
most 360 apart). Each direction on the wheel, counted in degrees
anticlockwise from the right, has the color of that angle in the image. The two
values are in degrees on a map in radians or mrad too (the image's unit says
which it is; without a unit, levels within ±2π mean radians). A wheel that
athina 1.50 or before put on such a map had wrong colors: open it with
**Edit color wheel…** and press **OK** to get the right ones. For
``-90`` to ``90`` (an axis, where θ and θ + 180° are the same) every color
appears twice, on opposite sides; for ``0`` to ``360`` it appears once. A new
wheel starts with ``-90`` and ``90``, and on the map of an XMLD fit whose
constraints kept K2 in another half turn with that one, ``0`` and ``180`` say. Use
a cyclic colormap such as ``twilight_shifted``. A map of directions, such as
that of the magnetization, opens in the ``cyclic`` colormap from −180° to 180°,
and its wheel goes once round with it: opposite directions have different
colors. The wheel follows the
colormap and the histogram levels and keeps its size when you zoom. Drag a
corner to resize it (it stays round); double-click it, or **Edit color
wheel…** in its menu, to change it.

**Colorwheel rotation** turns the wheel counter-clockwise, so that an angle φ
shows at φ plus the rotation: for a map whose 0° is not to the right. On an
XMLD angle map it starts at the right value: leave it at 0 when the image was
turned to the lab, and at −FoVRot when it was not (:ref:`xmld-unturned`; the
dialog then says when another number shows wrong directions). The picture in the
dialog shows the wheel as it will be drawn, its values marked. For arrows on
such an image, give the arrow map the same number as **Offset**
(:ref:`arrow-map`). When you rotate or
flip an XMLD angle map or a map of directions, a wheel that shows its directions
turns along. (On the
camera's image, which is mirrored, it is a mirrored wheel; the dialog says it.)

Drawings belong to the dataset: they show on every layer (marks on their
own), are saved with the experiment, and are copied and exported with the
image (without the selection handles). The dataset's drawing shows in the
first window open on it. Another window of the same dataset opened beside
it starts empty and draws apart: what you draw or delete there leaves the
first window and the dataset alone. Its drawing is saved with the
experiment's windows and in a saved graph of it, and goes when you close
that window; the next window opened when none shows the dataset's drawing
shows it again. An FFT leaves drawings out. A new image made from this one
(an average, a saved layer, an operation's result) keeps the scale bar and
the color wheel, which are still true there, but not the text and shapes;
**Duplicate** keeps everything. Saved-profile marks belong to their saved
profiles instead: renaming a profile renames its tag (unless you gave it
your own), removing it removes the mark, and they are kept with the profile
when the experiment is saved; neither **Duplicate** nor an image made from
this one shows them. A scale bar or color wheel added with an earlier
version of athina shows as a drawing object too. Starting an ROI
tool or a measurement closes the drawing tools.

.. rst-class:: clearfix

.. _window-title:

Window title
------------

A window's title is its dataset's name. **Window > Window Title…** (**⌘Y**,
as in Igor; Ctrl+Shift+Y on Windows and Linux) gives the window in front a
title of your own: type it and press Return. Leave it empty and the usual
title comes back.

* Only the title changes. The dataset keeps its name (⌘R in the Data Browser
  renames it), and figures and profiles made from the window still say which
  dataset they come from. **Export graphics** offers the title as the file's
  name.
* It works in image windows and in graphs: profiles, angle histograms, domain
  polar plots and peak fits. With the Data Browser or a panel in front, it
  changes the title of the image window or graph that was in front last.
  The **Window** menu and the lists of open graphs show your titles.
* Your title stays when the dataset is renamed, and goes when you close the
  window. It is saved with the experiment's windows and in a saved graph.

.. _duplicate-graph:

Duplicate a graph
-----------------

**⇧D** (**Graph > Duplicate Graph**) makes the image or graph in front again, a little
beside it, with a copy of its dataset. So you can try something on the copy, a filter or
other colors, and compare. The new dataset is the one that **Duplicate** (⌘D) in the Data
Browser makes: in the same folder, with a number behind the name and the same history. The
new window looks as the first one: layer and chunk, zoom, display range, color table, size,
axes, drawing and arrows. Nothing of the first one changes, and what you do to the copy stays there.

* The graph of a saved profile or spectrum works too. When it shows several, each is copied,
  and the new graph shows the copies with their colors, styles, names and legend.
* The graph of a profile that is not saved yet has no dataset. Save the profile first.
* With the Data Browser or a panel in front, it is the image or graph that was in front last.
* An ROI or a line drawn for a profile, and a link to another window, stay with the first window.

**Image > Make Copy** (⇧O) copies the dataset of the image in front, too, but shows it in a new
window as athina opens one: the whole image, with the default colors and range.

.. _saved-graphs:

Saved graphs
------------

Like Igor's window recreation macros, a saved graph keeps an image window
or a graph of curves under a name, so you can open it again as it is now.
Click the disk icon at the right end of the window's toolbar (in an image
window before the **Active** badge), or choose **Graph > Save Graph…** for the
window in front, and give it a name. athina offers **Graph**, then **Graph0**, **Graph1**, …, the first
one not in use, and you can type any other name. A name in use replaces
that saved graph, after asking (case does not count, as in Igor: ``graph``
is the same name as ``Graph``). A saved graph of an image keeps:

* the color table;
* the zoom and pan;
* the display range: the levels, **Auto** or **µ±3σ**, **Lock**, and
  whether **Hist**, **1:1** and **Tight** are on;
* the layer shown, and the chunk of 4D data;
* the titles, ranges and ticks you gave the axes (:ref:`image-axes`);
* the drawing, measurement marks included;
* the window's size and place, and its title if you gave it one.

When the image was turned, flipped or had its axes exchanged since, the graph
opens with all of it, without what you gave its axes and, after a turn or a
flip, without text and shapes; the status bar says so.

**Graph > Saved Graphs** lists them by name, each with its dataset in
brackets. Choose one and a new window of the dataset opens as it was saved;
windows already open stay as they are. The graph follows its dataset when
the dataset is renamed, and when it is calibrated (**Change Scaling…**):
the zoom and the drawing stay on the same pixels. When layers or chunks were
removed, inserted or put in another order since, it shows the image it was saved
with (by the image's name, or by its energy or what the layers have; athina
says when that image is gone and shows the nearest). When the place it showed
is not on the image any more (cropped, say), it shows the whole image, and
athina says so. A graph whose dataset was removed stays in the
list, greyed out, until you delete it with **Graph > Saved Graphs > Delete**,
which asks first.

A saved graph keeps the drawing of its window. Opened beside a window that
shows the dataset's drawing, the new window draws apart with the saved
drawing. Otherwise it shows the dataset's drawing, so when that changed
after the graph was saved, athina asks first: **Put back saved drawing**
(⌘Z with the drawing tools open undoes it), **Keep current drawing**, or
**Cancel**.

.. _saved-curve-graphs:

**A graph of curves** is the window of a saved profile or spectrum, with the
curves you added to it from any image or folder. Its saved graph keeps:

* the curves, their order, colors and styles, and which of them are hidden;
* the legend, the names you typed in it, and its place;
* the titles, ranges and ticks of the axes, the frame and the zoom;
* log axes, the grid, and what right-click > **Show as** shows;
* the drawing, and the marks of **Measure** with their scale;
* the window's size and place, and its title if you gave it one.

It keeps no copy of the numbers: it shows its datasets as they are when you open
it, also renamed or in another folder. A curve whose dataset was removed is left
out, and the status bar names it. When that was the window's own curve, the
first one, the next one takes its place. When an axis has another title or unit
since, all along it is shown, without what you typed for it. A profile that is
drawn live from an image has no dataset yet: save it first, and open it from the
Data Browser.

Saved graphs are saved with the experiment and come back when you open it
again; a new experiment starts with none. athina 1.81.7 and earlier list a saved
graph of curves as *dataset removed* and cannot open it; it stays in the
experiment.

.. _complex-data:

Complex data: Show as
---------------------

A dataset is complex when its values are stored as complex numbers, as the
object and probe of a PtyPy reconstruction are (:doc:`../file_formats`).
The values stay complex; as in Igor Pro, the window chooses what to show.
Its toolbar then has a **Show as** box between **t** and the copy button
(other images do not have it):

* **Magnitude** \|z\| (the default, as in Igor), **Real** or **Imaginary**
  part — with the usual colors and contrast.
* **Phase** — atan2(im, re), from −π to π, on a cyclic color table
  (twilight), so −π and π look the same. The contrast keeps the whole range
  −π…π while you change layers or zoom; **Auto** or **µ±3σ** take it from
  the values instead.
* **Color** — the phase as the hue (0 cyan, ±π red, as PtyPy shows it) and
  the magnitude as the brightness. The histogram and its levels, **Auto**
  and **µ±3σ** set the brightness.

The rest of the list:

* **Phase in degrees** — −180…180° instead of −π…π.
* **Unwrap phase** — removes the 2π jumps within each image (scikit-image's
  ``unwrap_phase``); the contrast then follows the values. This leaves a
  whole number of turns open. Profiles over the layers or chunks and
  **Extract to dataset…** put each layer on the turns nearest to the layer
  before it, so that a smooth change stays smooth: bright pixels (a large
  magnitude) count more in this than dark ones. The image shown stands
  alone and can differ from them by whole turns. Pixels whose value is exactly 0
  have no phase: they take no part and are shown as without unwrapping. Where
  they, or pixels without a value, cut the image into parts (a dead column),
  each part is put on the turns of the nearest pixels across the gap.
* **Color wheel** — the key of the Phase and Color views in the top-right
  corner of the image. Drag it elsewhere; Copy and Export graphics include
  it.
* **Extract to dataset…** — real datasets of the **magnitude**, **magnitude
  squared** (re² + im²), **real** or **imaginary** part, or **phase** (in
  degrees or unwrapped if ticked), with the same axes. It suggests the part
  shown. Right-click the image for the same command.
* **Remove phase ramp…** — multiplies each layer by e^(−iφ), φ the phase
  ramp a·x + b·y + c fitted to it (or the offset c only), so that its phase
  is flat around 0; the magnitudes stay as they are. Fit on the whole image,
  or on the ROI (an area without sample); with **Weight by magnitude** weak,
  noisy pixels count less. The slopes are the phase of the summed products
  of neighbouring pixels, which is exact for a ramp of less than π per
  pixel and does not see the 2π wraps; where they cancel there is no slope, and
  nothing is changed. Along an axis with uneven steps the
  ramp follows the axis values, and its slope is given per mean step. It
  changes the dataset; **Restore
  from backup** undoes it. Right-click the image for the same command.

The cursors (⌘I) read the part shown (``|z|``, ``Re``, ``Im`` or ``φ``); in the
Color view they add the phase. The window's choice is kept with saved graphs
and the experiment's layout.

**Combine as complex…** in the Data Browser's right-click menu makes a
complex dataset of two real ones with the same pixels: real + i · imaginary,
or magnitude · e^(i · phase) with the phase in radians or degrees. It takes
the axes and metadata of the first. The values are not converted: when the real
and the imaginary part are in different units, the status bar says so. For a magnitude squared made by Extract it
asks whether to take the square root.

How the tools treat complex data:

* **Kept complex:** average, binning, resampling, rotation, flip and
  rotate axes, normalising (complex division), FFT (of the complex values),
  Calculate (with ``real``, ``imag``, ``conj`` and ``phase``; ``minimum``,
  ``maximum`` and the comparisons ``<``, ``<=``, ``>``, ``>=`` take real
  values), crops (Partition region, Save current
  view), extracting, inserting and removing layers, Unpack to source (a real
  source given complex layers becomes complex), the 4D chunk tools, and
  the average, Gaussian and unsharp filters. A stack made of real and complex
  images is complex: the real ones get an imaginary part of 0, and athina says
  so. Their values are those of **Real**; the magnitude has no sign.
  Interpolation and filtering
  work on the real and imaginary parts, never on the magnitude and phase,
  as the phase wraps around.
* **Drift correction** finds the drift on the magnitude and moves the real
  and imaginary parts, by the shift or the matrix each method uses.
* **On the part shown:** Z-, line, plane, XPS and t profiles, ROI stats,
  the t–z map, domain segmentation, particle analysis and the angle
  histogram take what the window shows (the magnitude in the Color view);
  their results are named after it (``obj_phase_…``). **Compare** in a
  profile window takes the same part of the other dataset. Threshold, Edge
  detection, Flatten and Remove background, Centre histogram and the median
  and bilateral filters do too, but make a new dataset
  ``<name>_<part>_<tool>`` instead of changing the complex one.
* **Exports:** **File > Export > Image/stack…** writes the part shown, as
  TIFF holds real values; its dialog says which part, and the TIFF's
  metadata (``complex_part``) and a picture's JSON sidecar record it.
  athina experiment files keep the complex values.
* **Still real values only** (they say so; extract the part you need):
  optical density and element maps and the XMCD tools, which need
  intensities (the transmitted intensity of a ptychography object is its
  magnitude squared, \|z\|², which Extract makes), Spectral PCA, Robust PCA,
  FFT filtering, RGB composite, the domain polar plot, Fit XMLD map, the
  sum rules, XPS profiles from saved settings, the STXM reference fit and RGB
  conversions.

athina never drops an imaginary part without telling you: a tool that would
stops with an error.

.. _complex-curves:

Complex curves
~~~~~~~~~~~~~~

A complex 1D dataset (a complex Igor wave, ``Make/C`` in the console, an
FFT) opens in a curve window whose toolbar has a **Show as** box, as in
Igor's ``cmplxMode``:

* **Real + imaginary** (the default, as in Igor): the real part, and the
  imaginary part dashed in the same style. Igor draws the imaginary part
  half a point to the right; athina keeps it at its own x, so that cursor A
  reads both where they are.
* **Real**, **Imaginary**, **Magnitude** or **Phase** (atan2(im, re), in
  radians).

The 1D tools (**Process**, peak fitting, Calibrate, the 1D operations)
take the part shown, the real part with **Real + imaginary**, and name
their results after it (``wave_phase_smooth``). Tools that read a curve
from the Data Browser — sets, the sum rules, the STXM reference fit,
normalising by a curve, a curve dropped on another window — take the part
its window shows, or the real part without a window. The Data Browser draws
both parts, the imaginary one dashed, and says "complex"; **File > Export >
Export Profiles…** writes the real and imaginary parts as two columns
(``wave.real`` and ``wave.imag``), as Igor saves a complex wave. The
window's choice is kept with the experiment's layout.

In the Igor console, ``ModifyImage image, imCmplxMode=m`` and ``ModifyGraph
cmplxMode(wave)=c`` choose what the windows show; ``FFT`` gives complex
results, ``IFFT`` inverts them, ``WaveStats /C`` takes the real or
imaginary part, the magnitude or the phase, and ``MatrixOp`` keeps complex
results complex (:doc:`../console_guide`). ``Differentiate``, ``Integrate``
and ``Smooth`` work on both parts, and ``sum``, ``mean``, ``area`` and
``faverage`` give complex numbers; commands for real values (``MatrixFilter``,
``ImageStats``, ``WaveMax``, a key of ``Sort`` …) say that they need them.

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
  freely. Turn on **1:1** to keep the pixels square (a zoomed view stays
  where it is), **Tight** to keep the window fitted to the image (zoomed
  in, to the area shown).
* To give other windows the look of this one, press **Get settings** in
  the **Explore** panel (**Window > Panels > Explore**): it keeps the display range
  (H\ :sub:`low`, H\ :sub:`high`) with its **Lock** tick, the colormap,
  **1:1** and **Tight**. **Set settings** (**⇧C**) gives them to the window
  in front, whatever image it shows.
* **Copy** (or ⌘C) copies the figure with axes, for slides and notes.
  **⇧⌘E** exports it at the size and resolution you choose, as PNG, TIFF,
  JPEG, PDF or SVG, for publications (:ref:`export-graphics`).
* The badge at the right end of the toolbar says **Active** on the window
  operations act on. When the window's view is linked to another's
  (**Graph > Linked View**) it says **Active/L**, and the linked window shows
  **L**; their tooltips name the other window's image.
* The disk icon and the badge never make the window wider: in a very narrow
  window they move to a line of their own under the toolbar.
* **Processing > Stack/image operations > Partition wave / Partition layer**
  cut the marquee (or the ROI) from all layers or the shown layer.

See also: :doc:`z_profile` · :doc:`line_profile` · :doc:`shortcuts`
