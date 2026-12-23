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
from core-level rows. The sensitivity factors (``RSF``) are for Al Kα: a line
that Al Kα cannot excite has none.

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
   The first value of four curves, just above the calculated threshold, cannot
   be (V 3d 1 770 000 Mbarn at 10.2 eV, where 15 eV has 4.04; Ru 4d, Ne 2p and
   Tl 4f likewise), in the tables themselves. These curves begin at the next
   energy of the tables (15, 15, 21.2 and 155 eV), with the values given by
   Elettra, https://vuo.elettra.eu/services/elements/; below it athina has no
   cross section for them.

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
to the Fermi level.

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

LG4X lists one line of Ce 4d, Gd 4d, Er 4f and Tm 4f, where the X-ray Data
Booklet has one energy for both. athina adds the other line at that energy
(as LG4X has Pr 4d and Tb 4d), with its Al Kα sensitivity factor from the
table LG4X's factors come from: J. H. Scofield, *J. Electron Spectrosc.
Relat. Phenom.* 8, 129 (1976), Table 2: Ce 4d5/2 4.09, Gd 4d3/2 4.26,
Er 4f5/2 1.69, Tm 4f5/2 2.05 (C 1s = 1).

Gas elements
------------

The X-ray Data Booklet gives the energies of N\ :sub:`2`, O\ :sub:`2`,
F\ :sub:`2` and the rare gases relative to the vacuum level, 7–11 eV above
the Fermi-level binding energies of solids that athina uses (N 1s 409.9 eV,
where nitrides and organic nitrogen lie at 396.5–400 eV). These lines have
values of solids instead, each with its source in :mod:`pyathina.xps_reference`:

.. list-table::
   :header-rows: 1

   * - Line
     - Gas (booklet)
     - Used
     - Source
   * - N 1s, N 2s
     - 409.9, 37.3 eV
     - 399.0, 19.0 eV
     - Thermo Fisher XPS elements poster; xpsdatabase.com
   * - F 1s
     - 696.7 eV
     - 686.0 eV
     - Thermo Fisher XPS elements poster (metal fluorides 684–685.5, organic 688–689)
   * - Ne 1s
     - 870.2 eV
     - 862.3 eV
     - NIST SRD 20, implanted Ne (median of four)
   * - Ar 2p3/2, 2p1/2, 2s
     - 248.4, 250.6, 326.3 eV
     - 241.8, 243.9, 319.6 eV
     - NIST SRD 20, Ar implanted in graphite (Crist 1992)
   * - Kr 3d5/2, 3d3/2, 3p3/2, 3p1/2
     - 93.8, 95.0, 214.4, 222.2 eV
     - 86.85, 88.05, 207.4, 215.2 eV
     - xpsdatabase.com; NIST SRD 20 (Kr in Cu and Ag); 3p1/2 moved with 3p3/2
   * - Xe 3p, 3d, 4s, 4p, 4d
     - 940.6/1002.1, 676.4/689.0, 213.2, 145.5/146.7, 67.5/69.5 eV
     - 934/995, 669.5/682.1, 206, 139.7/140.9, 61.4/63.3 eV
     - xpsdatabase.com (Xe in graphite); NIST SRD 20 (Xe in Ag); 4p1/2 moved with 4p3/2

Rare gases are seen in solids implanted (argon from sputter cleaning); their
energies depend on the host by about 1 eV. Their other levels (Ne 2s/2p,
Ar 1s/3s/3p, Kr 4s/4p, Xe 5s/5p and the deep levels) are still the gas
values: no measured value of a solid was found. Cl 2p (200 eV) is already a
solid's value. H 1s and He 1s are not seen in XPS.

Spin–orbit splittings
---------------------

**+ Element…** in Peak fitting adds a doublet whose splitting is a measured
one where known: from Thermo Fisher's XPS element pages and the doublet
separations of NIST SRD 20, which agree within 0.05 eV (the middle of the
two where they differ by up to 0.1 eV). The differences of the booklet's
rounded energies were up to 0.45 eV off (Si 2p 0.40 for 0.61 eV, Ag 3d 5.7
for 6.0, Cl 2p 2.0 for 1.6, Cr 2p 9.7 for 9.25). Ga 3d (0.45) and As 3d
(0.69), which the booklet gives as one energy, are doublets; Ge 3d (0.58)
and Se 3d (0.85) replace the booklet's 0.6 and 0.9. Ar 2p is 2.15 eV (NIST,
implanted argon: 2.14; Thermo's 2.2 is rounded); Ir 4f is 2.95 eV (NIST:
2.90–3.01 for the metal, 2.90 for IrO\ :sub:`2`; Thermo's 3.2 is the
outlier). The splitting is fixed, except where it changes with the
chemical state: the 2p levels of Sc to Cu (Ti 6.1 eV metal, 5.7 in
TiO\ :sub:`2`; Ni 17.25 metal, 18.0 in NiO) and Ce 3d (18.6 eV, oxides),
which start at the value given and are fitted. The table lists the
booklet's energies of the partner lines (Cl 2p1/2 202.0 eV), not the main
line plus the measured splitting: calibrate on the main line.
Other doublets keep the booklet's difference, fixed. The booklet's own Na 2p
and Co 3p components are in the wrong order (by 0.16 and 1.0 eV); they are
shown as given.

Auger data
----------

Auger lines are XPS values: the kinetic energy of the peak (not of a
derivative spectrum), relative to the Fermi level, as NIST SRD 20 gives
them. On the binding-energy scale a line lies at hν − KE, whatever the
spectrometer's work function; in KE mode at KE − φ, the kinetic energy the
analyser measures, as the core levels. Lines whose first core hole lies
above the photon energy are not shown (Al KLL with Al Kα: Al 1s is at
1559.6 eV).

The energies are NIST's recommended values for the elements (C. J. Powell,
*J. Electron Spectrosc. Relat. Phenom.* 182, 11 (2010); M. P. Seah 1998 for
Cu, Ag and Au), and NIST records of compounds where the element is seen so
(O KLL 512.0 eV of transition-metal oxides, 506.7 eV in SiO\ :sub:`2`; F KLL 655.5 eV of fluorides; N KVV 379.2 eV
of BN); Na KLL is Thermo Fisher's 989.6 eV of sodium compounds. Ag, In, Sn
and Sb have both M4N45N45 and M5N45N45, Ar both L3M23M23 (1D, 211.0 eV,
and 3P, 212.8 eV); Au N67VV (71.23 eV), Pb and Bi N6O45O45 (95.8, 103.6 eV)
are NIST's too. An Auger line needs a core hole deeper than its own kinetic
energy: LG4X's "NOO" lines of the lanthanides and of Au to Pb (239 to 249
eV) start from 4d, and are not shown below its binding energy. Auger lines move with the chemical
state by several eV (Cu 918.7 metal, 916.6 Cu\ :sub:`2`\ O; Zn 992.4 metal,
988.5 ZnO).

Before, the table held LG4X's electron-beam AES energies (Mroczkowski and
Lichtman 1985: derivative spectra, vacuum level) and placed a line at
hν − KE − φ: Cu LMM at 562.1 eV for 567.9. Lines without a measured XPS
value keep those energies and are marked **(AES)**: they are a few eV
(up to about 10) from where XPS finds them. Open-source XPS programs were
compared (LG4X, KherveFitting, xpl, XPS-Explorer): most copy one of a few
tables without saying which; only NIST's values are used here.
