Photoemission database
======================

Interface
---------

**Utilities > Photoemission database...** opens the XPS reference data of the
elements. The window uses the bundled online LG4X Python
dataset directly, not the legacy ATH ``.ibw`` files. The periodic table supports
multiple selected elements, BE/KE display conversion, photon-energy and
work-function controls, core-level lines, Auger lines, relative sensitivity
factors, and photoionisation cross sections.

The display controls above the periodic table set the energy convention,
photon energy, work function, displayed energy range, and whether core levels,
Auger peaks, and photoionisation cross sections are shown. The line table uses
compact numeric formatting, so integer-valued energies are shown without
artificial trailing zeroes. Auger rows are shaded light gray to separate them
from core-level rows.

Cross-section plot
------------------

When ``Cross sections`` is enabled, athina plots the bundled Yeh-Lindau
photoionisation cross-section curves on a logarithmic cross-section axis. The
plot uses photon energy in ``eV`` on the x-axis and cross section in ``Mbarn``
on the y-axis. Moving the mouse over the plot shows a red crosshair with the
current photon energy and cross-section value.

For multi-element plots, the visual encoding is:

``element``
   Determines the line style or marker. Every cross-section curve belonging to
   the same element keeps the same style.

``line/orbital within an element``
   Determines the color. Different core-level curves for the same element use
   different colors while keeping the element's style.

This keeps all curves from one element visually grouped while still allowing
the user to distinguish individual core-level cross sections. The legend below
the plot uses the same style and color samples as the plotted curves. The line
table, cross-section graph, and legend are separated by draggable horizontal
splitter handles so their heights can be adjusted for the selected dataset.

Source priority
---------------

The future athina periodic-table and XPS tools should treat the local ATH
Igor datasets as the primary bundled reference, then apply audited online
overrides where the local and online values differ materially.

The source priority is:

``LG4X elementdata.py``
   The first runtime XPS periodic-table interface uses the online Python table
   at
   https://github.com/hidecode221b/LG4X/blob/master/Python/elementdata.py.
   Downloaded snapshots are stored in ``pyathina/xps_sources`` for runtime use
   and ``docs/xps_reference`` for audit visibility.

``ATH Igor datasets``
   The legacy ATH data were used for the consistency audit. The binding-energy
   wave carries the source note ``https://xdb.lbl.gov``. The current athina
   interface does not depend on these ``.ibw`` files.

``Yeh and Lindau``
   Photoionisation cross-section curves are bundled from the ATH copy of the
   Yeh-Lindau data table. The ATH photoionisation cross-section Igor wave is
   attributed to
   J. J. Yeh and I. Lindau, *Atomic Data and Nuclear Data Tables* 32,
   1-155 (1985), DOI: https://doi.org/10.1016/0092-640X(85)90016-6.

Discrepancy policy
------------------

Small numerical differences within ``0.2 eV`` are treated as equivalent. When
an audited core-level value differs beyond that tolerance, athina uses the
online value while keeping the source reference in code and documentation.

The current consistency check found ``1168`` overlapping ATH/LG4X core-level
binding-energy values. ``1164`` matched within ``0.2 eV``. The following
entries are intentionally overridden by :mod:`pyathina.xps_reference`. O 1s
and O 2s keep the ATH values ``531.0`` and ``23.0 eV``: the X-ray Data
Booklet's ``543.1`` and ``41.6 eV`` are those of O\ :sub:`2` gas, relative to the
vacuum level, while athina's binding energies are those of solids, relative
to the Fermi level. (N 1s, F 1s and Cl 2p of the booklet are also gas-phase
values; they have no ATH value to fall back on.)

.. list-table::
   :header-rows: 1

   * - Element
     - Level
     - ATH value
     - Online value used
     - Difference
   * - C
     - ``1s``
     - ``286.0 eV``
     - ``284.2 eV``
     - ``-1.8 eV``
   * - Cd
     - ``4d5/2``
     - ``0.7 eV``
     - ``10.7 eV``
     - ``+10.0 eV``

Auger data
----------

ATH and LG4X Auger relative sensitivity factors are consistent to floating
point precision. Auger kinetic energies need an explicit transition-family
mapping before they should be judged as discrepant: LG4X often uses family
labels such as ``KLL``, ``LMM``, and ``MNN``, while ATH stores resolved
transitions such as ``KL23L23`` and ``L23M23M23``.
