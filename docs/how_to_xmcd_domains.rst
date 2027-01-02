XMCD, XMLD, and domain-analysis how-to
======================================

Interactive XMCD
----------------

Open the interactive XMCD panel from the XMC(L)D tools with two same-shaped
datasets. ``w1`` is treated as the reference image and ``w2`` as the movable
image. The window works on copies of the two: when you process one of the datasets
meanwhile (Flatten Background, a filter), it goes on with the values of before and says
so. Open it again for the new ones.

Core controls:

``Factor``
   Scale ``w2`` before calculating ``(w1 - factor*w2) / (w1 + factor*w2)``.

``Zero in ROI``
   Finds the factor for you. A blue rectangle appears on the image: drag it, and its
   corners, to a place without magnetic signal, the substrate for example. The factor is
   the mean of ``w1`` there divided by that of ``w2``: with it both are equally bright
   there. It follows the rectangle, and ``w2`` when you shift or warp it. Where there is
   too little light for a factor the window says so, and the one before stays. One factor
   makes up for a different photon flux, which is the same all over the image; light that
   is uneven across one of the images needs **Flatten Background** or a flat field.
   Make the rectangle large, 40 × 40 pixels or more: the tooltip of the factor and
   ``Stats`` give the errors that the noise leaves, of the factor and of the zero. They
   are right for images as measured. For smoothed ones they are too small (up to twice
   after a Gaussian filter of 3 pixels), and so they are, by a third, in a rectangle of
   only 10 × 10 pixels.

``Drift px``
   Set the keyboard drift step size in pixels.

Arrow keys
   Translate the private working copy of ``w2``. Source datasets in the Data
   Browser are not modified.

``Align``
   w1 and w2 side by side with a crosshair each; put both on one feature
   (drag or click), then ``Apply shift`` moves ``w2`` so that the two meet.

``Hist``
   Show or hide the histogram panel and, under the toolbar, ``µ±3σ``, ``Lock``
   and the level fields.

``µ±3σ``
   Sets the contrast to mean ± three standard deviations.

``1:1`` and ``Tight`` (``t``)
   Control figure geometry in the same spirit as normal image display windows.

``Stats``
   Report average, standard deviation (of a sample, n − 1, as ``ROI stats``),
   and RMS values for ``w1``, scaled ``w2``, and the calculated XMCD image. With
   an area on the result (a rectangle, ellipse or polygon), the statistics use
   only its pixels. All three are of the pixels that both images have: not where one
   of them has no value, nor where a shifted ``w2`` only repeats its border.

   The XMCD is given twice. Its ``avg`` is the mean of the pixels' own values. The
   line below is that of the two means, (avg w1 − avg f·w2)/(avg w1 + avg f·w2). This is
   the one that **Zero in ROI** makes zero in its rectangle. They differ where the brightness varies. With few
   counts and a factor f far from 1 the first is wrong by about (f − 1)/(4 × counts per
   pixel): below some 20 counts bin the images *before* the XMCD.

``Save XMCD``
   Save the current result as a derived dataset with the factor, drift,
   optional warp metadata, and statistics snapshot.

Showing the sum image
---------------------

Press ``Show sum`` to open an auxiliary image for ``w1 + f*w2``, with ``f``
the factor: what the XMCD divides by. It updates interactively when the
factor, drift, or warp state changes. Press the button again to close the sum
image.

.. _leave-out-dark-pixels:

Where there is no light
-----------------------

An XMC(L)D of two intensities lies between −1 and 1. In a dark surround, once a dark
image was subtracted, the sum of the two images is noise around 0, and the ratio can be
anything, up to millions. Those pixels spoil the contrast, every mean, **Centre
Histogram** and **Segment**. The status bar and ``Stats`` say how many pixels lie beyond
±1; others beside them are as wrong.

Tick **Leave out dark pixels**: the result is empty (NaN) where the sum of the two images,
w1 + f·w2, is below 5 % of its median, that of the pixels with light. All commands after
that pass over these pixels. A sample part as dark as that goes too: take a smaller share
then. The share can be changed beside the tick. ``Stats``, the status bar and the history
say how many pixels were left out; the others keep their values to the last digit. The
factor that **Zero in ROI** finds is the same with and without it.

For the other XMC(L)D commands the tick is in the Operations Panel, under **Dichroism
Calculation**: for **XMC(L)D** (its window has the same tick), **Combinations**, **Split
stack** and **Random sample**, also when you start them from the menu. Of a stack each layer
is compared with its own median. An interactive window opens with the tick as it is in
the panel. **Normalise by image** has a tick of its own. All of them are off when athina
starts. A field of view that fills less than a tenth of the image is not
recognised as the lit part, and too little is left out.

Experimental affine warping
---------------------------

``Warp`` enables a three-point affine alignment workflow, in a window of its own:

1. Press ``Warp``. The warp window shows ``w1`` with three cursors.
2. Move the cursors to three recognizable features and press ``Reference``.
   The window switches to ``w2``, shown on ``w1``'s axes: pixel for pixel, as
   the XMCD pairs them. (Pressed again, ``Reference`` goes back to ``w1``.)
3. Move the cursors to the same features of ``w2``. athina calculates the
   affine transform from the point pairs, and the XMCD window shows a live
   preview.
4. Press ``Apply Warping`` to keep it. The warp window closes; closed without
   it, it leaves ``w2`` as it was. While the result is only a preview it cannot
   be saved.

The reference is remembered: when you press ``Warp`` again, also in a new
interactive XMCD of the same ``w1``, the cursors start where you set it last,
and on ``w2`` where the warp applied so far has them, so that you can refine it.
``Restore`` in the warp window starts afresh, with the cursors at their first
places and ``w2`` not warped; followed by ``Apply Warping``, it takes an applied
warp away.

The warp always resamples from the original private ``w2`` image plus the
current keyboard drift, avoiding cumulative interpolation damage. ``Restore`` in
the XMCD window undoes factor, drift and warp, and switches **Zero in ROI** and
**Leave out dark pixels** off.

Domain polar plots
------------------

Use **Analysis > Magnetism > Domains > Domain Polar Plot…** (or the Magnetism panel's **Polar
plot**) when you have two same-shaped maps:

``Polar-angle dataset``
   A map where each pixel stores an angle.

``Radius dataset``
   A map where the matching pixel stores the radial value to aggregate. With
   one map of directions selected, the size that belongs to it is chosen; when
   it has other pixels, lies turned, or there are two, none is, and the box
   says why.

For each pixel pair, athina bins the radius according to the angle. The
default angular bin width is 1° (a width is rounded to whole bins of the
period). Angle units can be degrees or radians: the dialog starts on the angle
map's units, or, without units, on radians when all its values lie within ±2π
and spread over more than half a radian, else on degrees.

Choose the domain periodicity:

``360°``
   Plot the full angular range directly. A map of directions, such as that of
   the magnetization, starts with this one.

``180°``
   Mirror the profile into anti-diametric points, useful for twofold domain
   symmetry.

``90°``
   Replicate the profile into fourfold symmetry.

The dialog also provides clockwise/counter-clockwise plotting, zero-angle
choice, mean/median/maximum radial statistic, optional absolute radii,
normalization, circular smoothing (over an odd number of bins), point display,
fill display, and line color.
The plotted polar data can be exported as CSV.

A radius below 0 (with **Use absolute radius values** off) is drawn on the opposite
side of the center. With ``180°`` and ``90°`` the plot then looks as with a radius
above 0; the CSV has the sign. The window says so. It also says when one of the two maps was
turned or flipped and the other was not, as far as their histories tell.

.. _angle-histogram:

Angle histogram
---------------

How many pixels point each way. **Analysis > Magnetism > Domains >
Angle Histogram** (or the Magnetism panel's **Angle histogram**, or **⌘K**, "angle") opens a
rose plot of the active image window, an angle map such as an XMLD angle
map. Each wedge is one angular
bin, as long as its share of the pixels, in the color its angle has on
the image. Angles count anticlockwise from the right, as on the color wheel;
when the image has a color wheel, the wedges take the wheel's colors (unless the
map has angles outside the wheel's first and last value). The rose
shows the angles of the map as they are: a wheel's **Colorwheel rotation** does
not turn it. A map of directions, such as that of the magnetization, is counted
over 360°, each direction apart; **Symmetry** changes to 360° for it by itself.

.. figure:: _static/manual/angle-histogram.png
   :alt: The angle histogram window.
   :width: 380px

   (1) which pixels count, (2) bins and symmetry, (3) labels, (4) the rose,
   (5) a series of roses.

The window follows the active image window. Click another image to count
it; move the layer slider, the ROI or the levels, and the rose follows.

``Pixels``
   ``Whole image``, or ``Inside the ROI``: a rectangle, ellipse or polygon
   drawn with **ROI Draw** in the Profilers tab.

``Only where``
   Count only pixels where another map of the same size, an amplitude say, is
   at least the value given: the angle of a weak pixel is mostly noise. A map
   with one layer serves every layer; a map with as many layers as the image
   goes layer by layer. When their layers are at other energies, or in units that athina
   does not convert (mT and T), the window says so. A 4D dataset is not listed: extract the chunk you
   want first (**Data > 4D Data**). For a map of **Fit XMLD Map** the other
   maps of the same fit come first. ``XMLD significance`` starts at 99 %
   (:ref:`xmld-maps`) and goes with the map that is counted: with a map of another
   fit in front, and for each dataset of a series, athina takes that fit's own, also
   after both maps were cut or smoothed alike. When that fit has none, none with the same
   pixels, or several that were changed, no map is chosen, nothing is counted, and the
   window says why. Any other map that does not fit the image in front is left out:
   all pixels count, and the window says so.
   Both maps must lie the same way: when only one of them was turned or flipped
   (**Image > Geometry > Rotate Image…**), the window says so, as far as their histories
   tell: they do for the maps of one calculation. For two maps of another program
   nothing is said, as one may have been turned to match. Turn the other one too.

``Angles in``
   Degrees or radians: from the map's units, else guessed from its values. When the
   units of the map change, it is set from them again. The
   phase of a complex image is read in the unit its window shows. Arithmetic in
   the console keeps the units: after ``map = map*180/pi`` type
   ``SetScale d 0, 0, "deg", map`` too, or the angles are still read as radians.

``Bin width`` and ``Symmetry``
   Bins of 1–30° (5° by default). A typed width is shown as the one used: a whole
   number of bins goes round. With ``180°``, θ and θ + 180° count as one
   axis, as XMLD sees them; ``90°`` folds four ways; ``360°`` keeps every
   direction apart. The rose repeats the folded bins around the circle.

``Wedge length``
   ``% of pixels`` or ``Pixels``. ``Area-true`` makes a wedge's area, not its
   length, follow the pixels.

``Labels``
   Degrees, or crystal directions: give the direction at 0° (right) and at
   90° (up), such as ``[100]`` and ``[010]``. The diagonals follow when the
   two are perpendicular and equally long. ``[1-10]`` is drawn with a bar
   over the 1.

``Series``
   One rose per layer, labelled with its z value (1.6 nm, 5 nm, …), or one
   per dataset selected in the Data Browser, of the layer its window shows (the
   first one without a window; 4D datasets left out): side by
   side, on one scale, in a column, a row or a grid. An axis has the color it
   has on the window's image, on every rose. A dataset whose units
   are degrees or radians is read in them, any other in the window's
   **Angles in**. Beside the phase of a complex dataset, complex datasets are counted
   by their phase too, and maps without units by their own values. **Save data…** there
   writes them all to one CSV.

``Save data…`` and ``Save as profile``
   The counts and percentages per bin as CSV, or as a profile in the Data
   Browser (``<name>_angles``) that records the image, layer, ROI and
   settings. The button in the plot's corner copies the figure.

.. _arrow-map:

Arrow map
---------

Which way the domains point, as arrows on the image. **Analysis > Magnetism > Domains >
Arrow Map…** (or **⌘K**, "arrow") opens the arrow map
of the front image window, beside it. Every change, the grid's offset too,
averages the blocks again and draws at once. The arrows stay when the
dialog closes; the button opens it again.

.. figure:: _static/manual/arrow-map.png
   :alt: An amplitude map with the arrows of its XMLD angle map, and the Arrow map dialog.
   :width: 720px

   (1) the angle map, (2) the block, (3) the grid, (4) weight and length,
   (5) the arrows on the grid's block borders, (6) what was drawn.

One arrow per pixel cannot be read, so the angle map is cut into blocks of
N × N pixels and each block gets one arrow at its centre: the *circular
mean* of its angles. Each angle becomes a unit vector, at 2θ for a 180°
period; the vectors are added (weighted, if a weight is chosen), and the
arrow takes the direction of the sum (halved again). An ordinary mean goes
wrong where the angles wrap: 179° and −179° are 2° apart, and their mean is
180°, not 0°. The length of the sum over the total weight is the block's
*uniformity*: 1 when every pixel has the same angle, near 0 on a domain
wall or in noise.

``Angles``
   The angle map: any real image with the window's pixels, those with
   angle units or a name such as phase, angle or direction first. The
   window may show another map, the amplitude say: the arrows go on it.
   The list shows the units ``deg``, ``rad`` or ``mrad``; a map without units is read
   as radians when all its values lie within ±2π and spread over more than
   half a radian, else as degrees, and the status says which.

``Period``
   ``180°``: θ and θ + 180° are one axis, as XMLD sees it, drawn as double
   arrows. ``360°``: directions, drawn as arrows. An XMLD angle map starts
   at 180°, weighted by the amplitude map of its fit, also when both were cut,
   scaled or smoothed since (a backup, ``_undo``, only when no other is left).
   When none is there, it has other pixels or lies turned, or there are several
   that were changed, nothing is the weight, and the dialog says why. On another map of the
   fit, the amplitude say, the arrows start with that fit's angle map.
   A map of directions, such as that of the magnetization, starts at 360°,
   weighted by the size that belongs to it: each arrow is the mean of the
   vectors of its block, and its one head points along the direction as it is
   seen on the image, also after you turn or flip the map.

``Block``
   N pixels square: 4, 8, 16, 32 or any size. A block needs half its pixels
   with an angle.

``Grid``
   Where the blocks start: ``Offset x`` and ``y``, in pixels from the
   top-left corner, less than a block. The pixels outside the grid, fewer
   than a block at each side, get no arrow; the status says how many.
   ``Centre`` sets the offsets that split the pixels left over evenly
   between the sides; change them from there as you like (after a new
   block size, press it again). Moving the grid by half a block shows
   whether a short or hidden arrow marks a wall or a block that straddles
   one. ``Show grid`` draws the block borders on the image.

``Weight``
   Pixels count by the value of this map, the XMLD amplitude say, so weak,
   noisy pixels count less. A missing or negative weight counts 0; of an XMLD
   amplitude that is nowhere above 0 the size counts (the constraint
   ``K1 <= 0`` gives one).

``Length``
   ``By uniformity`` (a wall gets a short arrow), ``Fixed``, or ``By
   weight`` (the block's mean weight over the largest). ``Hide blocks with
   uniformity below`` leaves out mixed blocks (0.5 by default).

``Color``
   ``By angle (cyclic)``: the hue goes once round over the period, so an
   axis has one color wherever it is; arrows of a map of directions have the
   colors in which that map opens. ``One color``, with an edge that
   shows on any image.

``Size``
   ``Length ×``: a full arrow's length in blocks (0.9). ``Line``: its width
   in screen pixels (2), the same at any zoom.

``Angle``
   0° points right and angles grow anticlockwise, as the image shows them
   and as the angle histogram counts them. ``Offset`` is where 0°
   points on the image; untick ``Anticlockwise`` for angles that grow clockwise
   from there. The arrows show the values of the map. An XMLD angle map in the lab needs neither: its
   angles are the directions on the image (:ref:`xmld-map`). When its image was
   not turned to the lab, new arrows start with the offset it needs, −FoVRot,
   and the status says when another one is set, with **Set them** to put it
   right (:ref:`xmld-unturned`). The **phase** map of athina 1.33 and earlier
   holds no directions, and the status says so: fit the stack again. It also
   says when the angle map lies turned against the image, as far as their
   histories tell. A drift correction with **Allow rotation** that turned
   layers of an angle map by 1° or more leaves its directions unknown, and the
   status says so: correct the images first, then make the map.

   New arrows on a window with a color wheel take the wheel's rotation as
   their offset (:ref:`drawing`), so that each arrow lies along the wheel's
   color of its value. The status says when the arrows and the wheel
   disagree, with **Match the wheel** to set ``Offset`` and ``Anticlockwise``
   as the wheel shows the angles. Pixels that are not square on the
   screen bend directions: the arrows follow the image, a wheel cannot
   (**Graph > Display Settings > Square Image**).

The arrows of a stack follow its layer when the angle map is the window's
own stack or has as many layers. With another number of layers its layer 0 is
used, and the status says so. They follow new values of the maps; they
go when the angle map is deleted, and drop a deleted weight. Saved graphs
and the experiment's layout keep them.

``Save as datasets…``
   Two small images on the grid of the block centres,
   ``<angles>_block<N>_angle`` (degrees) and
   ``<angles>_block<N>_uniformity``, with the settings and the grid's
   offset recorded.

``Export CSV…``
   One line per block: x, y, angle (degrees), uniformity, mean weight,
   pixels, 1 where it has an arrow, and the direction drawn (degrees).
   **angle** is the mean angle of the map, in the map's own frame;
   **direction drawn** is that of the arrow on the image, anticlockwise from
   the right: **Offset** plus the angle, or **Offset** minus the angle where
   **Anticlockwise** is off. Empty where there is no arrow.

``Copy to drawing layer``
   The arrows as drawing objects of the image, to move, recolour or delete
   one by one (at most 3000), in place of the arrow map; **Edit > Undo**
   takes them back. Like all drawing objects, they show on every layer.

``Remove arrows``
   Takes the arrows away; a change in the dialog, or the button, draws them
   again.
