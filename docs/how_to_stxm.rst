.. _stxm:

STXM: optical density and element maps
======================================

A scanning transmission X-ray microscope (STXM) records the intensity *I*
that passes the sample, pixel by pixel and energy by energy. The **STXM**
tab of the Operations panel (or **Operations > STXM**) turns such a stack into
optical density and element maps. It works on the image window in front, the
*target*, like the other tabs.

.. figure:: _static/manual/stxm-tab.png
   :alt: The STXM tab.
   :width: 380px

   (1) where I₀ comes from, (2) Calculate OD, (3) whether the target holds
   OD or intensities, (4) the pre-edge and on-edge layers, (5) averaging,
   (6) Make element map, (7) the OD spectrum and the RGB composite.

Load the stack first: an energy stack opens like any other (Import; NeXus
and other HDF5 files with an HDF5 profile). Align it if the sample drifted
(the Drift tab).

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
   size, or a stack of its shape. When the spectrum and the stack both give
   energies in one unit, they must agree: a spectrum recorded the other way
   round is reversed, one at other energies is refused.

**Calculate OD** saves ``<name>_od``, with the same axes, and opens it. Where
*I* or *I₀* is not positive there is no OD (no value); the status bar says
how many such values there were. The OD stack remembers its I₀ (the ROI and
its values, the value, or the dataset).

Element map
-----------

An element map is the jump of the OD at the element's absorption edge:
OD(on-edge) − OD(pre-edge). The rest of the sample absorbs the two energies
about alike and cancels.

``From``
   ``OD stack`` takes the difference of the OD. ``Intensities`` works on a
   stack of raw intensities, −ln(*I*\ :sub:`on` / *I*\ :sub:`pre`): the same
   jump up to a constant, ln(*I₀*\ :sub:`on` / *I₀*\ :sub:`pre`), the same
   for every pixel. It is set from the target: an OD stack made here is
   ``OD stack``.
``Pre-edge`` and ``On-edge``
   The two layers, with their energies. **Shown** takes the layer the target
   window shows: browse to the edge, press Shown.
``Average``
   Each side averages its layer and this many layers on either side, for
   less noise.

**Make element map** saves ``<name>_map``, one image at the on-edge energy,
and opens it. Each target keeps its own layers in the tab.

Spectra and composites
----------------------

``OD spectrum``
   The spectrum of the ROI on the target (the Z-profile): on an OD stack,
   the OD spectrum of that area. Save it to compare areas or use it as I₀.
   **Plot > OD spectrum (STXM)** does the same.
``RGB composite``
   Up to three element maps, selected in the Data Browser, in one image and
   their overlap classes: :doc:`how_to_rgb_composite`.

Results carry their history under ``pyathina_stxm`` and in the image
operations record, like every analysis (:doc:`provenance`).
