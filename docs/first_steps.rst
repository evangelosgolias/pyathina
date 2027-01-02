.. _first-steps:

First steps: the example
========================

New to athina, or no data at hand? **File > Open Example Experiment** makes a small
experiment with a folder for each kind of work. The data are made up, so the right
answers are known, and you see at once whether your result is right.

.. figure:: _static/manual/first-steps.png
   :alt: The example in the Data Browser, and beside it its notebook.
   :width: 100%

   The example: (1) its folders, (2) the notebook **Start here** with the steps.

Nothing can break: **File > Open Example Experiment** gives a fresh copy at any time,
and **File > Save Experiment As…** keeps yours. athina asks before it replaces an
experiment with unsaved changes.

.. list-table::
   :header-rows: 1
   :widths: 24 46 30

   * - Folder
     - What you do
     - What should come out
   * - 1 XMCD image
     - From raw images with drift and the detector's pattern to an XMCD image
     - +0.08 and −0.08
   * - 2 Sum rules
     - Magnetic moments from the spectra of one domain
     - orbital 0.09 µ\ :sub:`B`, spin 1.98 µ\ :sub:`B`
   * - 3 XMLD map
     - Which way the spins lie, from 13 images
     - 0°, 60° and −60°
   * - 4 XPS
     - A core level with two components
     - 84.00 and 85.10 eV, 20 % in the second
   * - 5 STXM
     - How much of each oxide
     - 30 nm FeO, 20 nm Fe₂O₃
   * - 6 Band map
     - A band along the energy and both momenta
     - its top at −0.30 eV
   * - 7 Magnetization map
     - The direction of the magnetization, from XMCD images with the light from five directions
     - it goes round in both squares; size 0.06

The answers hold within the noise, which is in the data as in a measurement.

From raw images to an XMCD image
--------------------------------

This is the everyday work at a PEEM, in one go. ``CL_raw`` and ``CR_raw`` hold 12
frames each, taken with left and right circular light at the L₃ edge of iron while the
sample drifts.
``flat_field`` shows only the detector.

.. figure:: _static/manual/first-steps-xmcd.png
   :alt: A raw frame with a mottled pattern and scratches, the corrected average, and the XMCD image of four squares.
   :width: 100%

   From raw images to XMCD: (1) one raw frame, (2) the average after **By Image** and
   **Auto Drift**, (3) the XMCD image.

1. Double-click ``CL_raw``. Select ``flat_field`` in the Data Browser, then
   **Image > Normalise and Background > By Image**.
2. Double-click the new ``CL_raw_norm_img``: the pattern of the detector and the
   scratches are gone. Choose **Image > Drift Correction > Auto Drift**, then press **A** for the average
   of the frames.
3. The same with ``CR_raw``.
4. Click the average of CL, then ⌘-click the average of CR (Ctrl-click on Windows and
   Linux); their names end in ``_avg``. Press **⇧X**, Interactive XMC(L)D: w1 is CL, w2
   is CR. Press **Align**, click the same speck of dust in both images, then **Apply
   shift**. **Save XMCD** keeps the result.
5. Double-click the result and Shift-drag a rectangle inside a triangle. Click inside
   it and choose **ROI stats**: **V_avg**, the mean, is the answer.

The bright triangles are +0.08 and the dark ones −0.08; the others and the ground
beside the squares are 0. New datasets appear below the folders.

More: :doc:`basics/xmcd`, :doc:`how_to_operations`.

Magnetic moments
----------------

1. Double-click ``Fe_plus`` and move the slider to about 708 eV: four triangles
   appear. Shift-drag a rectangle inside the lower one. (**Z** shows its spectrum.)
2. **Analysis > Magnetism > XMCD Sum Rules…** takes the same area in ``Fe_minus``, and finds the
   element and the edges.

The moments are those of iron with 3.39 holes, for fully circular light along the
magnetization. In the upper triangle, which is magnetized the other way, both are
negative.
More: :doc:`how_to_sum_rules`.

Which way the spins lie
-----------------------

In this sample the spins lie along the polarization at which a patch is brightest.

1. Select ``XMLD_stack``, then **Analysis > Magnetism > Fit XMLD Map…** with **First angle** −90
   and **Angle step** 15.
2. Double-click the new map whose name ends in ``xmld_angle``, then **Analysis > Magnetism > Domains >
   Arrow Map…**

The map is the stack upside down: athina flips it to how the light sees the sample.
More: :doc:`how_to_xmld_map`.

A core level
------------

1. Double-click ``Au_4f``, then **Analysis > Peak Fitting…**
2. Press **+ Element…** and choose Au 4f. Do it twice. Drag the circle of the second one
   onto the top of the small peak at about 85 eV.
3. **Run fit.** The two lines of the second component together have 20 % of the area.

More: :doc:`how_to_peak_fitting`.

How much of each oxide
----------------------

1. Double-click ``oxides_OD``, then **Analysis > STXM > Reference Fit…**
2. **From Data Browser**: add ``FeO_1nm``, then ``Fe2O3_1nm``, each once. Press **Fit
   all**.
3. The maps are in the new folder ``oxides_OD reference fit``. Double-click the two named
   after the oxides: their values are nanometres.

Where the two discs overlap there is both. More: :doc:`how_to_stxm`.

A band map
----------

1. Double-click ``band_map``, then **Graph > Slice Viewer**. Drag the lines in the three
   pictures: the cuts follow.
2. **Draw line** makes a cut along any line.

The sharp band opens downwards; its top is 0.30 eV below the Fermi level.
More: :doc:`basics/slice_viewer`, :doc:`how_to_band_maps`.

The direction of the magnetization
----------------------------------

``Co_xmcd`` holds finished XMCD images, one layer for each of five directions of the light.
The sample was turned under the light, and the images were turned back and laid on each
other. The light comes in 16° above the surface; the z axis says where it goes on each image.

1. Click ``Co_xmcd`` and choose **Analysis > Magnetism > Magnetization Map…**
2. Step through the layers with the arrow keys: the squares stand still, and the orange
   arrow, the light, goes round.
3. All three answers have a green tick. Look at the maps under **Show**, then **Save Maps**.
4. Double-click ``Co_xmcd_m_angle`` in the new folder, then **Analysis > Magnetism > Domains > Arrow Map…**

The magnetization goes round in both squares, anticlockwise in the left one and
clockwise in the right one. In the left square it points to 0° in the lowest triangle, to
90° in the right one, to 180° in the uppermost and to −90° in the left one.
More: :doc:`how_to_magnetization_map`.
