.. _stxm:

STXM: optical density, element maps and reference fits
=======================================================

A scanning transmission X-ray microscope (STXM) records the intensity *I*
that passes the sample, pixel by pixel and energy by energy. The **STXM**
panel (**Window > Panels > STXM**, or a tab of the Operations panel when ticked
in Preferences > Workspace; its commands are also in **Analysis > STXM**) turns such a stack into optical density, element
maps and maps of materials with known spectra. It works on the image window
in front, the *target*, like the other tools.

.. figure:: _static/manual/stxm-tab.png
   :alt: The STXM panel.
   :width: 380px

   (1) where I₀ comes from, (2) Calculate OD, (3) whether the target holds
   OD or intensities, (4) the pre-edge and on-edge layers, (5) averaging,
   (6) Make element map, (7) Reference fit, (8) the OD spectrum and the RGB
   composite.

Load the stack first: an energy stack opens like any other (Import; NeXus
files with their axes, other HDF5 files with an HDF5 profile). A SoftiMAX stack is the
``.hdr`` file of the scan, or its folder: its ``.xim`` images load with it,
at the header's energies (see :doc:`file_formats`). Align it if the sample
drifted (the Drift tab).

Optical density
---------------

By Beer–Lambert, *I* = *I₀* e^(−μt): the **optical density**

.. math::

   \mathrm{OD} = -\ln(I / I_0) = \mu t

grows with the absorption μ and the thickness t. *I₀* is the intensity
without sample; ``I₀ from`` says where it comes from:

``ROI on an empty area``
   The mean of an ROI on a part of the image without sample, energy by
   energy. Draw a rectangle (or ellipse or polygon) with ROI Draw in the
   Profilers tab, or press **Calculate OD** first and draw it then: the OD
   follows as soon as the rectangle is drawn.
``A value``
   One I₀ for every pixel and energy. How I₀ changes with energy then stays
   in the OD; an empty area or an I₀ spectrum takes it out.
``A dataset``
   A spectrum with one value per energy (a saved 1D profile, such as the
   Z-profile of an empty area of another stack), an image of the target's
   size, or a stack of its shape. When the I₀ spectrum or stack and the target
   both give energies in one unit (meV, eV and keV are converted), they must
   agree: an I₀ recorded the other way round is reversed, one at other energies
   is refused (off by half an energy step or more, at any energy: in fine steps
   over an edge half a fine step; layers closer than a monochromator can tell apart,
   0.07 eV at 700 eV, among wider steps count as one energy measured again). So is one of which an energy is missing, and an I₀ over binding energy for a stack over
   kinetic energy, or the other way round.

**Calculate OD** saves ``<name>_od``, with the same axes, and opens it. Where
*I* or *I₀* is not positive there is no OD (no value); the status bar says
how many such values there were. The OD stack remembers its I₀ (the ROI and
its values, the value, or the dataset); with All chunks on, the ROI's values of
each chunk, in the order of the chunks.

With few photons the OD comes out too high: by about 1/(2\ *N*) on average for *N*
counts in a pixel (0.05 at 10 counts, 0.02 at 25, 0.005 at 100), and pixels that
counted zero have none. Averaging the OD afterwards, over an area, in a map or in the
reference fit, does not take this out. Below about 50 counts per pixel **bin the
intensities** before Calculate OD, not the OD after it. −ln of the mean intensity of
an area is no way out: it is right only where the thickness is even. The status bar
says when many pixels hold fewer than 25, and the history of the result keeps the
number of such layers; athina cannot know whether the values of your detector are
photon counts.

Element map
-----------

An element map is the jump of the OD at the element's absorption edge:
OD(on-edge) − OD(pre-edge). The rest of the sample absorbs the two energies
about alike and cancels.

``From``
   ``OD stack`` takes the difference of the OD. ``Intensities`` works on a
   stack of raw intensities, −ln(*I*\ :sub:`on` / *I*\ :sub:`pre`): the same
   jump up to a constant, ln(*I₀*\ :sub:`on` / *I₀*\ :sub:`pre`), the same
   for every pixel; a pixel without light on one of the layers used has no value. It is set from the target: an OD stack made here is
   ``OD stack``. Pick it by hand for optical densities made elsewhere.
``Pre-edge`` and ``On-edge``
   The two layers, with their energies. **Shown** takes the layer the target
   window shows: browse to the edge, press Shown.
``Average``
   Each side averages its layer and this many layers on either side, for
   less noise. **Intensities** averages the intensities before the logarithm:
   the map then differs from that of the OD stack by a little more than the
   constant, where the OD changes within those layers. A pixel with no value
   on one of the layers averaged (no light came through at the peak) stays
   empty, and the status bar says how many: the other layers alone would make
   a thick place look thin.

   The two layers you picked stay the same images when others are removed,
   inserted or turned round.

**Make element map** saves ``<name>_map``, one image at the on-edge energy,
and opens it. Each target keeps its own **From** and layers in the tab.

.. _stxm-reference-fit:

Reference fit
-------------

Where a pixel holds several materials, each with a known spectrum, its OD is
the sum of their spectra, each times how much of it the beam passes:

.. math::

   \mathrm{OD}(E) = \sum_k c_k\,R_k(E)\quad(+\ \text{a constant})

**Reference fit…** finds the amounts *c*\ :sub:`k` of every pixel by least
squares, as the stack fit of aXis2000. Calculate the OD first, bring the OD
stack's window to the front and press it: the **Reference fit** window opens
beside it.

.. figure:: _static/manual/stxm-reference-fit.png
   :alt: The Reference fit window.
   :width: 680px

   (1) the references, (2) where they come from, (3) the amounts, (4) the
   energies fitted, (5) the folder for the maps, (6) the ROI's OD, each
   reference's part and the fit, (7) Fit all.

References
   ``Add file…`` reads text files with an energy and a value on each line
   (spaces, tabs, commas or semicolons between them, decimal commas as
   spreadsheets save them in many countries); titles and comments are left
   out. ``From ROI`` takes the OD spectrum of the ROI on the stack: draw it
   on an area of only one material. ``From Data Browser`` takes a saved
   spectrum (a 1D dataset, such as an OD spectrum); spectra dragged from the
   Data Browser onto the list come in too. Where a reference has no value at an energy
   between its others (an empty cell, ``N/A``, or a layer without a value in the ROI) nothing is
   filled in: that energy is left out of the fit, and the window says so. Tick the references to fit and
   double-click a name to change it: the maps take the names.
``Kind``
   ``OD of 1 nm``: the OD of 1 nm of the material; its map is the thickness
   in nm. ``μ/ρ (cm²/g)``: the mass absorption coefficient, as in CXRO's
   tables, with the ``Density`` in g/cm³; its map is the thickness in nm
   too. ``OD spectrum``: any OD spectrum, such as that of an area of only
   this material; its map is how much of it there is, 1 = as much as there.
   A file gets the kind its values suggest: check it. The spectrum of an
   area, from the ROI or saved before, is an ``OD spectrum``.
``Shift``
   Added to the reference's energies, for a spectrum measured on another
   beamline or taken from a table, often a few tenths of an eV off. Energies
   outside a reference's range, shift included, are left out of the fit. A
   reference keeps the energy units of the stack it was added on (shown in
   its row); on a stack in keV a reference in eV is converted, and the
   other way round. A file whose energies meet the stack's only when read
   in the other of eV and keV (a table in eV, a stack in keV) is taken in
   that unit, and the window says so.
``Amounts``
   ``Not negative`` keeps every amount at zero or above (non-negative least
   squares, as aXis2000). Noise that would go below zero is cut too, so the
   map of an area without the material averages to about 0.4 times the noise of
   a pixel, not to 0: for the amount in an area use **Try ROI**, or untick it.
   ``Constant offset in each pixel`` adds a constant
   OD to each pixel, for what the references leave out at every energy
   (other elements, an I₀ a little off); it gets a map of its own.
``Energies``
   The energies fitted; **All** takes every energy of the stack, and stays
   All when the stack's energies change (a new energy scale, a layer added).
``Save in``
   The new folder for the maps.
``Error maps``
   Saves the standard error of each amount beside it, as ``<name>_error`` in the
   same unit. It comes from how far the pixel's OD lies from the fit, and takes
   the noise as that of counted light, which grows with the OD: it is only for
   optical densities, and of a stack of intensities it can be 0 or many times too
   large. An amount below twice its error may be noise. With few energies (below
   about 10) the error is itself uncertain. With **Not negative** it is the error of
   the fit without that limit: how far noise alone moves the amount.
   The error says nothing about a missing or shifted reference, which can move the
   amounts by more, about I₀, or about the OD that is too high at few
   counts. For the average of an area use **Try ROI**; do not divide the error
   by the root of the number of pixels.

**Try ROI** fits the ROI on the stack at once and draws its OD, each
reference's part and the fit, with the amounts and the residual below. It
follows the ROI as you move it, and the references and options as you
change them; with no ROI, press Try ROI and draw one. Pixels with no value at
some energy are left out of the ROI's OD at all energies; the legend says how
many pixels it is the mean of.

**Fit all** fits every pixel in the background (**Window > Background
Tasks**) and saves in a new folder a map per reference, named after it, the
errors and the offset if asked, and ``residual``: the RMS OD the fit leaves in each pixel.
The residual holds the noise too, which grows where little light comes through,
so with few photons it looks like the thickness. A material is missing from the
references, or one is off, where the residual is higher than in other places of
the same thickness, or where Try ROI shows a difference that follows the
energy. Pixels with no value at an energy fitted (no light came through,
or a rotation left a corner empty) stay empty, and the status bar says how
many. The border that **drift correction** moved in is not empty: it repeats
the edge pixels of the layers, and the amounts there are not the sample's.
Crop it before the fit (**Partition wave**).

Each map remembers its fit: bring a map's window to the front and press
**Reference fit…** to have its references and options back, on the OD stack
it was fitted on.

Spectra and composites
----------------------

``OD spectrum``
   The spectrum of the ROI on the target (the Z-profile): on an OD stack,
   the OD spectrum of that area. Save it to compare areas or use it as I₀.
   **Analysis > STXM > OD Spectrum** does the same.
``RGB composite``
   Up to three element maps, selected in the Data Browser, in one image and
   their overlap classes: :doc:`how_to_rgb_composite`.

Results carry their history under ``pyathina_stxm`` and in the image
operations record, like every analysis (:doc:`provenance`).
