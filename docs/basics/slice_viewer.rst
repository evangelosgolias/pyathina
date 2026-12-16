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
5. **Save slice** keeps a cut as a dataset.

Each cut has a color. Its view has a frame in that color, and the line in that
color in the other two views shows where it is taken.

Steps
-----

1. Select the stack in the Data Browser. It need not be displayed.
2. Right-click it and choose **Slice viewer**, or choose **View > Slice Viewer**
   (or **⌘K**, "slice"). Of several selected stacks, each gets its window. With
   an image window in front, the menu and ⌘K open that image.
3. Move a cut:

   * drag its line in another view;
   * click in a view: both its lines go there;
   * type an index, or a value such as ``44.2``: the nearest slice is taken;
   * turn the wheel over a view: its own cut moves, slice by slice;
   * press the arrow keys in a view you clicked: its lines move. **Page Up** and
     **Page Down** move its own cut. With **Shift**, ten slices at once.

4. Choose a cut under **Save slice**, or **All Three**.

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
  slices is empty.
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
* The viewer follows its dataset: processing, a new name, another chunk of 4D
  data. Of complex data it shows the magnitude, and saves the complex values.
* The axis names come from the dataset: give your own with **Data > Change
  Scaling…**.

For a cut along a line of any direction, use the :doc:`plane profile
<plane_profile>`.

See also: :doc:`plane_profile` · :doc:`z_profile` · :doc:`image_window`
