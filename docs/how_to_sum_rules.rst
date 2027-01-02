.. _sum_rules:

XMCD sum rules: orbital and spin moments
========================================

**XMCD sum rules** gives the orbital and spin magnetic moments of an element
from two absorption spectra taken with opposite helicity (or opposite
magnetization): an L₂,₃ edge (2p → 3d: Fe, Co, Ni, Mn…) or an M₄,₅ edge
(3d → 4f: Gd, Tb, Dy…). Open it from **Analysis > Magnetism > XMCD Sum Rules…**, the
Magnetism panel's **Sum rules** or ⌘K, "sum rules".

.. figure:: _static/manual/sum-rules.png
   :alt: The XMCD sum rules window with Fe L₂,₃ spectra of one domain.
   :width: 100%

   (1) w1, w2 and where their spectra come from, (2) the edge, the element
   and its holes, (3) the four points of the edge step, (4) the XAS with
   the steps and the points to drag, (5) the XMCD with its integrals p and
   q, (6) the moments with their error bars from the noise, (7) Copy,
   Export and Save.

Work through it in this order:

1. **Spectra.** w1 is μ+, w2 is μ−: two energy stacks of one size, or two
   saved z-profiles. For stacks, **Region** takes the mean over the area
   drawn in w1's image window (the same pixels in w2; with several windows
   of w1, the active one), or over the whole image; drag or redraw the
   area, or change w1 or w2, and the results follow. Select the two
   datasets in the Data Browser before opening the window to start with
   them; else w1 is the image in front and w2 another stack of its size,
   one of the same folder first. **Match w2 to w1** scales and shifts w2
   so its levels at the pre- and post-edge points are those of w1: it
   removes a different I₀ or gain of the two helicities. It takes the
   dichroism to be zero at both points: where some is left (a pre-edge point
   on the foot of the white line), m\ :sub:`orb` shifts, and the ± does not
   say so. **Subtract a line
   through the pre-edge** is for a background that falls over the scan
   (:ref:`pre-edge-line`).
2. **Edge.** The edge and the element are guessed from the energy range
   (again when spectra of another range come in),
   and n\ :sub:`h` from the element: ▾ lists the metal (Fe 3.39, Co 2.49
   holes, from band-structure calculations) and the usual ions
   (10 − n for a 3dⁿ ion, 14 − n for 4fⁿ). Type another value if you know
   better: the moments scale with it.
3. **The four points.** The edge step (the absorption that is not into the
   3d or 4f shell) is drawn as two arctan steps, 2 : 1 for L₃ : L₂ (3 : 2
   for M₅ : M₄), through the level of the XAS at the **pre-edge** point and
   at the **post-edge** point (each the mean within ± **Average**). The two
   **edge** points are the centres of the steps: **Find inflection points**
   puts them on the steepest rise before each white line. Drag any point on
   the XAS graph, or type its value; **Find points** places all four again.
   The background must be flat over the scan, or a straight line (see
   :ref:`below <pre-edge-line>`): a light or a background that
   falls by a few per cent shifts m\ :sub:`spin` by 10 % or more when the
   edge step is small against it. Divide by I₀ first. When the level after
   the edge falls below the one before it, the white lines can point against
   the step: r is negative then, the moments mean nothing, and the line under
   them says so.
4. **Integrals.** p is the XMCD integral over the first edge, up to the
   **L₃ | L₂ split** (**Auto**: the minimum of the XAS between the white
   lines; drag the dashed line to set it), q over both edges, r the
   integral of the XAS minus the steps. The dashed running integrals on the
   right axes should end flat: if they still climb at the post-edge point,
   move the point out or check the steps.
5. **Corrections.** p and q are divided by P\ :sub:`c`·cos θ: the degree of
   circular polarization, and the angle between the beam and the
   magnetization of the area (in PEEM, of the domain under the area).
   **Spin correction** multiplies the spin moment, for an ion whose spin
   sum rule is known to be off (see below); 1 for metals.

**Undo** and **Redo** (⌘Z, ⇧⌘Z) step through every change.

.. _pre-edge-line:

A line through the pre-edge
---------------------------

**Subtract a line through the pre-edge** takes a straight line through the
blue region off both spectra before everything else, for a background or light
that falls over the scan. Drag the region or its edges on the XAS graph, or
type them; it stays before the first edge point.

* The scan must start 12 eV or more before the first edge. With less, the line
  does more harm than good, and the window says so.
* The region must end 4 eV or more before the first edge (it starts out with 8
  where there is room). The foot of the white line tilts the line, and the
  window says that, too.
* The grey line under the moments gives them without the line, too: a large
  difference means that the background matters.
* A light that falls by 13 % still leaves m\ :sub:`spin` some per cent too
  small: dividing by I₀ is better where you have it. On a flat background the
  line changes m\ :sub:`spin` by some per cent, too: leave it off there.
* Both spectra lose a line with the same *relative* slope (the sum of the two
  slopes over the sum of the two heights in the region). With a line of its
  own for each, the foot of the dichroism in the region would tilt the XMCD
  and change m\ :sub:`orb`.
* So the heights must be those of the light: take off dark counts first (a
  fixed difference between w1 and w2 spoils m\ :sub:`orb`), but no
  background. Spectra near 0 before the edge have no line to share, and the
  window says so.

The ± count the noise of the line. The region is kept with the results
(``pre_edge_line`` under ``settings``, in **Copy** and **Export** as "line
subtracted, pre-edge region").

The formulas
------------

All integrals are taken on the spectra divided by the edge step of the XAS
(**Formulas** shows them):

``L₂,₃``
   m\ :sub:`orb` = −4q n\ :sub:`h` / 3r and
   m\ :sub:`spin`\ :sup:`eff` = −(6p − 4q) n\ :sub:`h` / r
   (Thole et al., Phys. Rev. Lett. 68, 1943 (1992); Carra et al., Phys.
   Rev. Lett. 70, 694 (1993); Chen et al., Phys. Rev. Lett. 75, 152
   (1995)).
``M₄,₅``
   m\ :sub:`orb` = −2q n\ :sub:`h` / r and
   m\ :sub:`spin`\ :sup:`eff` = −(5p − 3q) n\ :sub:`h` / r.

The moments are in μ\ :sub:`B` per atom. The spin moment is the *effective*
one, m\ :sub:`spin` + 7⟨T\ :sub:`z`⟩ (L₂,₃) or + 6⟨T\ :sub:`z`⟩ (M₄,₅): the
magnetic dipole term is not separated. m\ :sub:`orb` / m\ :sub:`spin`\ :sup:`eff`
needs neither n\ :sub:`h` nor P\ :sub:`c` nor θ, which makes it the most
robust number.

Error bars and checks
---------------------

``± (noise)``
   One standard deviation from the noise of the spectra: the noise of w1
   and w2 is estimated from what a smoothing leaves in the half where the
   spectrum changes least, and the analysis is
   repeated on 200 copies of the spectra with as much noise again added
   (the points kept). A w2 at energies of its own is put on those of w1; its
   noise is taken and added at its own energies. An energy measured several
   times counts once, with the mean of its readings and the noise of that
   mean. It does not hold the systematic errors: the points,
   n\ :sub:`h`, P\ :sub:`c` and θ. It is the point-to-point noise only: slow
   changes of the light (ring current, beam position) are not in it and can
   be 10 times larger, so divide both spectra by I₀ first. Take the spectra
   as measured: smoothing or interpolating them beforehand makes the ± too
   small. The noise is taken as equal at all energies, as measured beside the
   lines. Counts scatter more on the white lines: with little background under
   them the true errors are up to about 1.4 times the ±, with a background
   higher than the lines they agree.
``Post-edge point ± 2 eV``
   The summary line under the moments says how much they change when the
   post-edge point moves by 2 eV either way: a large change means the
   steps or the range need care. Where the scan goes that far on one side
   only, the line has − or + for ±.
``Remarks``
   A line in the warning colour says when r is negative, when the edge step is
   hardly more than its noise, when the region of a line through the pre-edge
   is too short or too near the edge, when that line is too steep, and when the
   spectra look smoothed. **Copy**, **Export**, **Save** and the table of a set
   have it too.

A negative spin moment usually means w1 and w2 are the other way round:
**Swap** them. For Ce, Pr, Nd and Sm the spin moment is opposite the orbital
moment (J = L − S), so there a negative orbital moment says so.

Limits
------

* The spin sum rule is approximate for ions, where the 2p₃/₂ and 2p₁/₂
  edges mix: about 5–10 % off for Ni²⁺ and 5–20 % for Fe²⁺, worse for
  Mn²⁺ and of no use for Mn³⁺ (Piamonteze et al., Phys. Rev. B 80, 184410
  (2009)); for Ti, V and Cr the two edges overlap too much for it.
  **Spin correction** takes a factor from such calculations.
* Electron yield (as in PEEM) saturates at grazing incidence: for films
  thicker than a few nm the white lines are damped and m\ :sub:`orb` comes
  out wrong (Nakajima et al., Phys. Rev. B 59, 6421 (1999)).
* The sample must be saturated (or the magnetization along the beam known
  through θ), and the two spectra must come from the same area.

Results
-------

``Copy``
   The moments, their errors, the integrals and the settings, tab
   separated, for a spreadsheet.
``Export``
   A CSV file: the results as comment lines, then the energy, μ+, μ−, the
   XAS and the steps (edge step = 1), the XMCD and the two running
   integrals.
``Save``
   The XMCD, the XAS and the edge steps (edge step = 1) as z-profiles in
   the Data Browser (the XMCD opens), named after w1. Each holds the whole
   analysis under ``pyathina_profile_operation`` > ``pyathina_sum_rules``:
   the sources and the area, the points, the integrals, the moments and
   their errors. With an area, the saved XMCD marks it on w1's image.

.. _moment-maps:

Moment maps
-----------

**Maps** (in the toolbar, for two energy stacks) makes maps of
m\ :sub:`orb`, m\ :sub:`spin`\ :sup:`eff` and their ratio from every pixel of
w1 and w2, with the settings of the window: the four points, the L₃ | L₂
split, n\ :sub:`h`, P\ :sub:`c`, θ, the spin correction and the line through
the pre-edge. **Each pixel** says how:

*fitted with the window's spectra* (as W. Kuch et al., Surface Science 480, 153 (2001))
   The spectra shown in the window are the reference, and every pixel is
   compared with them:

   1. The light of w1 and w2 differs from place to place. In each pixel w2 is
      multiplied by a straight line in energy, found outside the peaks.
   2. The pixel is set to 0 before the edge and to 1 above it.
   3. The difference w1 − w2 of the reference is cut at the split. Its two
      parts are fitted to the difference of the pixel, which gives one strength
      for L₃ and one for L₂.
   4. The strengths and the integrals of the reference give p and q of the
      pixel; r is that of the reference.

   The moments of a pixel are its own: they need not be in the ratio of
   those of the reference. In raw images they have three to four times less
   noise than the integrals.
*integrated by itself*
   Every pixel goes through the sum rules alone, as the spectra of the window
   do. Take this where the shape of the spectra changes over the image (another
   oxidation state, a shifted line).

.. important::

   For the fit, draw the region of the window **inside one domain**. Opposite
   domains cancel in the reference; without a clear dichroism athina makes no
   maps and says so. Take the images as measured: with a background taken off,
   the light cannot be corrected. A straight line corrects light that changes
   by a few per cent over the energies; where it changes more, athina says by
   how much the moments are uncertain.

   Two things come first:

   * **Take off the dark level of the camera** when w1 and w2 were exposed for
     different times or in different light: it does not grow with the light, and
     no line in energy corrects it. The fit makes a false m\ :sub:`orb` of it,
     also where there is no magnetism (**Match w2 to w1**, in the window and for
     the integrals, corrects it).
   * **Correct the drift between w1 and w2**, for the integrals, too. Where they
     lie a few tenths of a pixel beside each other, the edges of a structure show a large false
     m\ :sub:`orb`, of opposite sign on opposite sides, while m\ :sub:`spin`
     hardly changes. The ± does not hold it. athina measures how far w2 lies
     beside w1, from the edges in the images, and says so after the fit from about
     0.1 pixels on; drift from energy to energy within a stack it does not see. The rim of
     the field of view counts as an edge: where the drift correction has moved it, the
     message comes although the sample lies right. A pattern of
     the camera is taken off *before* the drift correction, which moves it over
     the sample; the ± is too small otherwise.

In the dialog:

``Binning``
   The mean of b × b pixels first: less noise, fewer
   pixels (the size the maps will have is shown). A pixel that has a value at
   an energy in only one of w1 and w2, as at the border after a drift
   correction, is left out of both there, and the message at the end counts
   them; so it is in the spectra of a region. (∞, as after a division by an
   I₀ of 0, is no value either.) Where the camera pixels that have a value are
   not the same at all energies, uneven light between them can pass for a line
   in the spectrum of the bin: the status bar counts these pixels of the maps, too.
   The ± takes into account how many camera pixels there are at each energy. Maps need images of 2 × 2 pixels or more.
``Match w2`` (only for the integrals)
   When **Match w2 to w1** is ticked in the window. *In each pixel* is right
   also where the light of the two helicities differs over the image, but it
   adds the noise of the few pre- and post-edge points: take a larger binning,
   or a wider **Average** at the two points. *Once, for the whole image* takes
   one scale and one offset from the mean of all pixels: up to four times less
   noise, for light that is even. A difference of 0.5 % from left to right
   already makes false domains; the message at the end says so when it is
   clear.
``Leave out``
   Pixels whose edge step is below this share of the median edge step (no
   sample, a shadow, a dead corner) come out empty (NaN) instead of as
   huge noise. The median is that of the pixels with an edge, at least a fifth
   of the edge step in the window: islands stay, however much of the image is
   substrate. A pixel that has the same count at every energy in w1 or w2
   comes out empty, too.
``Maps``, ``the ± of each`` and ``Save in``
   Which maps, and the name of the new folder (in the current data folder)
   they go to. For the fit, **the ± of each** adds a map of the standard error
   of each (``m_spin_eff_error``…), from how far the pixel lies from its fit.
   The noise of the reference moves all pixels together and is not in it. Each
   map keeps how it was made, the fitted ones with the reference.

The maps are made in the background (**Window > Background Tasks** shows
the progress). When something must be known about fitted maps, a message says
it at the end, and the history of each map keeps it: a region over opposite
domains, a noisy reference, light that a straight line corrects only roughly,
light that moves the moments of the region itself (the maps then differ from
the window), w2 that lies beside w1, or pixels whose spectra have another shape. For maps integrated
by themselves the status bar says in how many pixels r is negative (see step 3
above).

.. _inspect-moment-maps:

The fit of one pixel
~~~~~~~~~~~~~~~~~~~~

**Inspect** in the toolbar, or **Analysis > Magnetism > Inspect Moment Maps**, shows how
well the fit describes one pixel. Cursor A appears on a map (from the menu also
on w1 or w2, when that image is in front), and the window ``Fit of one pixel``
shows the pixel under it: its two spectra, corrected and normalised, and their
difference with the fitted curve. Drag the cursor, or move it with ⌥ and the
arrow keys.

The lines above the graphs give the moments with their ± and the two
strengths: 1 is the dichroism of the reference, a negative number the opposite
domain. Two buttons draw the errors in the lower graph, one at a time; press a
button again to hide them. **Error bars** shows how far the points scatter about
the fit (one standard deviation; longer where the signal is larger, as the noise
grows with it). **Error band** shows how well the fitted curve is known (one
standard error, without the noise of the reference). **Save** adds the difference and the curve to the current data folder
(``<w1>_p<p>_q<q>_data`` and ``_fit``), **Copy** copies the graphs. Closing the
window removes the cursor, and the other way round.

It works in a saved experiment, too, as long as w1 and w2 are in it and were
not changed (nor given another scale) since the maps were made.

.. _sum-rules-sets:

Sets of areas
-------------

With two energy stacks of one size as w1 and w2, the blue bar under the
toolbar offers the **sets of areas**: two or more Z profiles saved from
areas of an image of that size (draw an area, **Z profile**, save it;
repeat). Choose a set in **Set**: each area is averaged in both stacks
(the **Region** box is off meanwhile), and ◀ and ▶ step through the areas.

``Sum rules of all``
   The sum rules of every area with the window's points and settings as
   they are (set them up on one area first).
``Results of the set…``
   One row per area: its pixels, the edge step, m\ :sub:`orb`,
   m\ :sub:`spin`\ :sup:`eff`, their ratio, m\ :sub:`total`, p, q and r,
   and "check w1/w2" where the signs suggest w1 and w2 the other way round.
   When w1 or w2 is changed afterwards, the rows stay as they were made, with
   a note that says so, until **Sum rules of all** makes them again.
   **Copy table** and **Export…** (CSV, all digits); a double-click shows
   that area.

**Save** saves the curves of the area shown, with the area in their
record. See :ref:`spectrum-sets` for what makes a set.

See also: :doc:`basics/xmcd` · :doc:`how_to_peak_fitting` (the same four
points as a fit background)
