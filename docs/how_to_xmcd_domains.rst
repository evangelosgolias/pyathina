XMCD, XMLD, and domain-analysis how-to
======================================

Interactive XMCD
----------------

Open the interactive XMCD panel from the XMC(L)D tools with two same-shaped
datasets. ``w1`` is treated as the reference image and ``w2`` as the movable
image.

Core controls:

``Factor``
   Scale ``w2`` before calculating ``(w1 - factor*w2) / (w1 + factor*w2)``.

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
   Report average, standard deviation, and RMS values for ``w1``, scaled
   ``w2``, and the calculated XMCD image. If a rectangular ROI is active, the
   statistics use only that ROI.

``Save XMCD``
   Save the current result as a derived dataset with the factor, drift,
   optional warp metadata, and statistics snapshot.

Showing the sum image
---------------------

Press ``Show sum`` to open an auxiliary image for ``w1 + w2``. It updates
interactively when the factor, drift, or warp state changes. Press the button
again to close the sum image.

Experimental affine warping
---------------------------

``Warp`` enables a three-point affine alignment workflow:

1. Press ``Warp``. A separate warp window opens showing ``w1``.
2. Move the three cursors to recognizable reference points.
3. Press ``Reference``. The button is highlighted and the same window switches
   to ``w2``.
4. Move the three cursors to the corresponding points on ``w2``.
5. athina calculates the affine transform from the point pairs and updates
   the XMCD image live.

The warp always resamples from the original private ``w2`` image plus the
current keyboard drift, avoiding cumulative interpolation damage. If a
reference is already set, ``Restore`` returns the warp cursors to the reference
positions. To start over from scratch, turn ``Warp`` off and on again.

Domain polar plots
------------------

Use ``Magnetism/Domains > Make domain polar plot`` (or **Plot > Domain
polar plot…**) when you have two same-shaped maps:

``Polar-angle dataset``
   A map where each pixel stores an angle.

``Radius dataset``
   A map where the matching pixel stores the radial value to aggregate.

For each pixel pair, athina bins the radius according to the angle. The
default angular bin width is 1°. Angle units can be degrees or radians, with
degrees as the default.

Choose the domain periodicity:

``360°``
   Plot the full angular range directly.

``180°``
   Mirror the profile into anti-diametric points, useful for twofold domain
   symmetry.

``90°``
   Replicate the profile into fourfold symmetry.

The dialog also provides clockwise/counter-clockwise plotting, zero-angle
choice, mean/median/maximum radial statistic, optional absolute radii,
normalization, circular smoothing, point display, fill display, and line color.
The plotted polar data can be exported as CSV.

.. _angle-histogram:

Angle histogram
---------------

How many pixels point each way. **Operations > Magnetism > Domains > Angle
histogram** (or **Plot > Angle histogram**, or **⌘K**, "angle") opens a
rose plot of the active image window, an angle map such as an XMLD phase
map. Each wedge is one angular
bin, as long as its share of the pixels, in the color its direction has on
the image. Angles count anticlockwise from the right, as on the color wheel;
when the image has a color wheel, the wedges take the wheel's colors.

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
   goes layer by layer. A 4D dataset is not listed: extract the chunk you
   want first (**Operations > 4D data processing**).

``Angles in``
   Degrees or radians: from the map's units, else guessed from its values.

``Bin width`` and ``Symmetry``
   Bins of 1–30° (5° by default). With ``180°``, θ and θ + 180° count as one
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
   per dataset selected in the Data Browser (4D datasets left out): side by
   side, on one scale, in a column, a row or a grid. **Save data…** there
   writes them all to one CSV.

``Save data…`` and ``Save as profile``
   The counts and percentages per bin as CSV, or as a profile in the Data
   Browser (``<name>_angles``) that records the image, layer, ROI and
   settings. The button in the plot's corner copies the figure.
