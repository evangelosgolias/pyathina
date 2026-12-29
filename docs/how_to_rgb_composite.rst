.. _rgb-composite:

RGB composite and overlap classes
=================================

Three maps of one area, element maps say, in one image: where each element
is, where two of them meet, and where all three are together.

Open it
-------

* Select one to three maps in the Data Browser, right-click and choose
  **RGB composite…**;
* or press **RGB composite** in the Explore tab (Compare / transform), or
  choose **Image > RGB Composite…**; both start from the Data Browser
  selection;
* or press **⌘K** and type "rgb".

A stack of two or three layers gives its layers as the maps. The maps must
have the same size: align them first (:doc:`how_to_operations`, Drift
correction). A map can also be one layer of a longer stack: the **Layer** box
appears beside it and starts at the layer its image window shows.

RGB composite
-------------

.. figure:: _static/manual/rgb-composite.png
   :alt: The RGB composite window.
   :width: 640px

   (1) the two modes, (2) the maps, (3) each map's levels, (4) the colors,
   (5) the legend.

Each map lights its color between its **Low** and **High** level: black at
Low, full color at High. **γ** above 1 brightens the faint parts of a map.
**Auto levels** sets the levels from the 1st to the 99th percentile of each
map, as each map does when it is picked. Such levels follow the map when it is
processed (centred about zero, say); levels that you type stay.

Where maps overlap, the colors add: red + green = yellow, red + blue =
magenta, green + blue = cyan, all three white. The legend's three disks show
the mixes.

``Colors``
   ``Red, green, blue``, or ``Color-blind safe``: orange, sky blue and
   reddish purple (the Okabe–Ito colors), mixed at 65 % so that every
   overlap keeps a color of its own for normal, protan, deutan and tritan
   vision. At full brightness two of the overlaps would both be white.

Overlap classes
---------------

.. figure:: _static/manual/rgb-classes.png
   :alt: The overlap classes of three maps.
   :width: 640px

   (1) how the threshold is set, (2) the threshold, (3) the class table,
   (4) saving.

Each map counts as *present* in a pixel at or above its threshold. Three maps
give eight classes: none, each map alone, each pair and all three. Each class
has its own color, from the eight Okabe–Ito colors, which color-blind eyes
tell apart too; "none" is black, and gray marks pixels where a map has no
value.

The threshold of each map is set by

``Otsu``
   the level that best splits the map's pixels into two groups (Otsu's
   method). Between two groups well apart it takes the middle of the gap. It
   splits a map without two groups as well, one of noise alone into halves:
   half of the area then counts as present. The window says so where the
   histogram has no dip at the threshold and the threshold lies within the
   spread of the largest group. Smooth or bin the map first, or set
   the threshold by hand; an element that is not there has no right threshold.
``Manual``
   the level you type.
``Low level``
   the map's Low level (of the RGB composite), following it.

The table gives the pixels of each class, their share, and their area when
X and Y have the same calibrated units. With two maps, the classes of the
missing third stay out of the table.

Save the result
---------------

``Save composite``
   The maps as one three-layer dataset, ``<maps>_rgb``. It remembers the
   maps, layers, levels, γ, thresholds, colors and mode: open it with
   **RGB composite…** and the window shows it again as it was made. For a map
   that has gone, or was processed since, it uses its own layer.
``Save class map``
   The class of each pixel as a dataset, ``<maps>_classes``: 0 none, 1 the
   first map, 2 the second, 4 the third, and their sums for overlaps (3 the
   first two, 7 all three); no value where a map had none. The image window
   shows it in the class colors, with its levels locked. **RGB composite…**
   opens it with the maps it was made of; the window names a map that is no
   longer in the experiment, or that gives other classes since it was
   processed, and says when pixels that had no value have one now.
``Save class mask``
   One class as a mask, ``<maps>_mask_<class>``: 1 in the class, 0
   elsewhere. Use it as an "Only where" map or in **Calculate**.

The window copies like any graph (the corner button or ⌘C). When the maps
change (filtered, aligned, removed), the window follows when you come back
to it.
