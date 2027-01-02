Slice viewer
============

A stack seen from three sides at once: cut along its rows, its columns and its
layers. Made for band maps (kx, ky, energy), and for any stack where a feature
runs through the layers.

.. figure:: ../_static/manual/slice-viewer.png
   :alt: The slice viewer with a band map: two cuts with the energy upwards, and one layer.
   :width: 100%

   The slice viewer of a band map.

1. **Layers against x**, taken at one y.
2. **Layers against y**, taken at one x. The layers point up in both.
3. **One layer**, as the image window shows it.
4. **Index and value** of each cut: type either.
5. **Save** keeps a cut, or a profile, as a dataset.

Each cut has a color. Its view has a frame in that color, and the line in that
color in the other two views shows where it is taken.

Steps
-----

1. Select the stack in the Data Browser. It need not be displayed.
2. Right-click it and choose **Slice viewer**, or choose **Graph > Slice Viewer**
   (or **⌘K**, "slice"). Of several selected stacks, each gets its window. With
   an image window in front, the menu and ⌘K open that image; so does **Slice
   viewer** in the image's right-click menu.
3. Move a cut:

   * drag its line in another view;
   * click in a view: both its lines go there;
   * type an index, or a value such as ``44.2``: the nearest slice is taken;
   * turn the wheel over a view: its own cut moves, slice by slice;
   * press the arrow keys in a view you clicked: its lines move. **Page Up** and
     **Page Down** move its own cut. With **Shift**, ten slices at once.

4. Choose a cut under **Save**, or **All Three**.

Good to know
------------

* **⌘I** puts a cursor A on each view, in the view's color, to read values
  (:ref:`cursor-a`). Drag it, or hold **⌥** and press the arrow keys. The line
  under the view gives its place and the value there, after averaging; in a
  narrow window only the value, and the whole line in its tooltip. The cuts stay
  where they are, and a cursor stays at its place while you step through the
  slices. **⌘I** again hides the three.
* **Average** averages that many neighbouring slices around each cut, against
  noise. At an end of the data there are fewer. The average is that of
  **Average Stack**: of angles the circular mean, and empty where one of the
  slices is empty. Wider than one, it shows as a colored band around each line:
  the band in the cut's color covers the slices that are averaged in the view
  with that frame.
* Every new slice gets its own contrast, as the image window was set: **Auto** or
  **µ±3σ** (under **Hist**). Levels that you move in a histogram stay, until you
  press one of the two. **Same contrast in all** gives the three views the same
  levels. A color map chosen in one histogram is used in all.
* The third view has y growing downwards, as image windows do. Tick **y up** to
  turn it round; athina remembers it. The box carries the name of your axis.
* **Shift** and the wheel zoom, and dragging moves the picture. An axis shows the
  same part in every view. Double-click to see everything.
* The line below the views reads the value under the mouse, or where the lines
  cross.
* A saved slice is named after its cut, such as ``map_y97``, and has the
  stack's axes with their names and units. Its history says where it was taken
  and how many slices were averaged.
* From an image window that is open, the viewer takes the layer shown and the
  color map; else it starts in the middle of the stack.
* Layers whose values turn back, as a field run up and down, or that all have
  one value, cannot be the axis of a picture: the two upper views count the
  layers then. The boxes, the curves along the layers and saved profiles have
  the values. Of two layers at the value typed, the nearer one is taken.
* The viewer follows its dataset: processing, a new name, another chunk of 4D
  data. Of complex data it shows the magnitude, and saves the complex values.
* The axis names come from the dataset: give your own with **Data >
  Change Scaling…**.

Profiles
--------

Curves through the stack, read off the views as you move the cuts.

.. figure:: ../_static/manual/slice-viewer-profiles.png
   :alt: The slice viewer with profiles docked to the first view, and the Profiles column with a line drawn in the third view.
   :width: 100%

   Profiles of a band map: docked to one view, and along a line.

1. **A view's dot**: click it for the profiles along that view's two lines.
   Click again to take them away; only one view has them at a time.
2. **Along the horizontal line**, above the view. It shares the view's axis
   (here kx), and the mark shows where the vertical line crosses.
3. **Along the vertical line**, at the view's outer side, turned on its side
   (here the energy curve). It shares the view's vertical axis.
4. **Draw line**, **Draw path** and **Draw area**: draw in any view. **Line
   width**, beside them, is for the profiles; the views have **Average**.
5. **Along the line**, at the view's cut.
6. **The plane**: the line through every slice of the view's cut axis.

**Profiles** in the toolbar shows the column on the right. Its three pages:

* **Crossing**: the curves along the three axes through the place where the
  lines cross. They follow as you drag a cut.
* **Line**: along the line, the profile at the view's cut, and the plane under
  the line. Drawn in the ky–kx view of a band map, the plane is the energy
  along the line.
* **Area**: the mean over the area, along the axis the view is cut across (the
  energy for an area in the ky–kx view).

Steps
~~~~~

1. Click a view's dot, or press **Profiles**.
2. For a straight line or an area, press **Draw line** or **Draw area** and drag
   in a view. Drag the ends of a line or path, or the edges of an area or the
   area itself, to move it. The ends of a line and the middle of an area stay
   on the picture.
3. For a path of several segments (M–Γ–K–M), press **Draw path** and click its
   points one after the other; double-click the last, or press **Return**. **⌫**
   takes the last point back, and a drag does nothing. The
   profile and plane run along the whole path, with a mark at each point. Type
   names for the points above the graphs, with spaces between them
   (:doc:`../how_to_band_maps`). A point added on a segment afterwards is named
   ``?`` until you type its name; the other names stay with their points.
4. Move the cuts as usual: every curve follows. Drag a colored mark in the
   column to move its cut.
5. Choose a profile under **Save**.

While you draw, the line below the views says what to do. There is one line or
path, and one area: a new one replaces the one before. To remove what is drawn:

* press its button, and press it again without drawing (**Esc** instead leaves
  drawing and keeps it);
* or press **⌫**, or the trash button of the column.

What is drawn shows while the **Profiles** column shows. Without the column it
is hidden, not removed.

Good to know
~~~~~~~~~~~~

* **Line width** sets how many slices across each line are averaged: across
  the two lines of a view, across the crossing curves (of each other axis) and
  across a drawn line. Wider than one, it shows along a drawn line as a band,
  and around each cut line that a profile uses as two dashed lines in the cut's
  color. (The filled band there is **Average**.) The crossing curves take Line
  width only, not Average. A docked profile also averages the slices that its view
  averages (**Average**), so it is what the view shows along its line; so is the
  profile along a drawn line.
* The averages of the docked and the crossing curves are those of
  **Average**: one empty value makes the mean empty, and of angles the mean is
  circular. Across a drawn line, pixels without a value are left out of the
  mean, as in the :doc:`line profile <line_profile>`; so is every such pixel of
  an area, as in the :doc:`Z profile <z_profile>`, which takes every pixel the
  area touches.
* A level line runs along the view's horizontal axis and an upright one along
  its vertical axis: their profiles have that axis. A slanted line has its
  length from its first end, in the axes' unit when both have the same one.
  Across kx and the energy a length has no unit, so it is counted in pixels of
  the view, along the line as it runs there where the steps are uneven.
* Two points of a path at one place count as one, with the name of the first.
* Values between pixels along a drawn line are interpolated linearly. A map of
  angles takes each sample from its nearest pixel.
* Of complex data the curves show the magnitude; a saved profile keeps the
  complex values.
* **⌘I** puts a cursor on each curve of the column too.
* **Copy** (**⌘C**) copies the three views as a picture, with the graphs of
  the column while it shows; **File > Export > Graphics…** (**⇧⌘E**) writes
  that picture to a file.
* Double-click the numbers of an axis for its title, range and ticks
  (:ref:`image-axes`); right-click > **Text…** for font, size and color.
  This lasts while the viewer is open.
* Right-click a view for its own commands: save its slice, copy it alone,
  its profiles, draw, show everything.
* A title in the column that is cut short shows whole when the mouse rests
  on its graph.
* A new viewer opens as the last one was left: its size, the column, **Hist**
  and **Same contrast in all**. **Average** and **Line width** start at 1 each
  time, since they change the numbers.
* A saved profile is named after what it is: ``map_zprof`` along the energy,
  ``map_xprof`` along kx, ``map_lprof`` along a line, ``map_pprof`` for the
  plane and ``map_zarea`` for an area. Its record says where in the stack it
  was taken, which slices were averaged and how wide the line was.
* The window never grows for the profiles: the views give up the room, and the
  column takes a quarter of the window at most.

For a cut along a line of any direction, use the :doc:`plane profile
<plane_profile>`.

See also: :doc:`../how_to_band_maps` · :doc:`plane_profile` · :doc:`z_profile` · :doc:`image_window`
