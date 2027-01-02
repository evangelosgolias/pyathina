.. _peak_fitting:

Peak fitting: XPS core levels and XAS edges
===========================================

**Peak fitting** fits a spectrum with peaks, edge steps and a background:
chemical states in an XPS core level, or the white lines and the edge step
of an absorption spectrum. In a Z, line, XPS or saved profile window,
choose **Process ▾ > Peak fitting…**; or activate the window and choose
**Analysis > Peak Fitting…** (or ⌘K, "peak"). The window fits that curve; the curve itself is not changed.

.. figure:: _static/manual/peak-fit.png
   :alt: The peak fitting window with an Au 4f doublet and a second state.
   :width: 720px

   (1) Run fit, Undo and Redo, (2) the set of spectra shown
   (:ref:`spectrum-sets`), (3) the energy axis, (4) the background,
   (5) adding peaks, element lines, steps and templates, (6) a component,
   (7) its handle on the graph, (8) the fit range, (9) the residuals and the
   table.

A core level that is wider than one image of the dispersive plane is stitched
first: :ref:`stitch-spectra`.

Work through it in this order:

1. Check the **Axis**. Binding energy runs from high to low; there the
   Shirley background and the tail of a metal line grow toward high binding
   energy. Kinetic energy runs the other way. **Photon energy (XAS)** adds
   edge steps and the normalization. The axis is set from the curve's axis
   name (also in German, Swedish or Greek, and ``BE``, ``B.E.``, ``E_B``,
   ``KE`` or ``Ekin``); change it if that guessed wrong (between kinetic and
   binding or photon energy, the ΔE of every doublet changes its sign with
   it).
2. Drag the edges of the **fit range** (the dashed lines) around the
   peaks: only the points inside are fitted, and the background starts at
   its ends.
3. Add the components. **+ Peak** puts a peak where the data rise most
   above the model, with its height and width from there: press it once per
   peak you see. **+ Element…** adds a core level from the XPS table at its
   binding energy, as a doublet for p, d and f levels (Fe 2p3/2 and 2p1/2:
   13.1 eV apart, 1:2). The splitting **ΔE** is a measured one where known
   (see :doc:`xps_reference`) and fixed; for the 2p levels of Sc to Cu and
   Ce 3d, whose splitting changes with the chemical state, it starts at the
   metal's value (Ce: the oxides') and is fitted. A line whose energy lies
   outside the fit range is put on the tallest peak; the text under the
   graph says so. Check the positions against your reference: chemical
   shifts move the lines.
4. Set what is known and fix it: type a value and tick **Fix**. Typical:
   the doublet's **ΔE** and **Ratio**, or a position from a reference.
5. Press **Run fit** (⌘↩). The free values change, each with its error
   (± one standard deviation from the fit), and the table shows positions,
   heights, widths and areas. **± —** is a value the data do not determine:
   the heights of two lines at one place, or a line where there are no data.
   Fit the data as measured: smoothing or interpolating makes the ± too small
   and lowers the lines. From 40 points on, the errors take the noise as it is
   at each point: counts scatter more on a strong line than beside it. They
   are never smaller than the usual least-squares errors, which other programs
   give (the saved fit keeps those as ``error_even_noise`` where they differ).
   With fewer points they are those errors, for equal noise at all points. On
   edge steps the two levels count as exact, and the errors of the widths there
   are up to about twice too small. The text under the graph says which errors
   they are, when neighbouring residuals are alike, and, below 40 points, when
   the scatter is clearly larger on the lines. A line narrower than about two
   steps of the energies hangs on a single point, and one point does not show its
   noise: from 40 points on, the text says that some ± can then be many times too
   small (with fewer points they are for equal noise anyway). Measure such a line
   with finer steps.
6. Look at the **residuals** (data − fit): structure that stands out of the
   noise is a missing component, or a wrong background.

**Undo** and **Redo** (⌘Z, ⇧⌘Z) step through every change, fits, the
axis and the normalization included.

Components
----------

Each component has its own card:

``Shape``
   **Voigt** (a Gaussian, the instrument, convolved with a Lorentzian, the
   lifetime: the usual choice), **Gaussian**, **Lorentzian**,
   **Doniach–Šunjić** (the asymmetric line of a metal, broadened by a
   Gaussian; **Asymmetry** sets its tail), **Step (arctan)** and **Step
   (erf)** (absorption edges; their **Width** is that of the rise).
``Position``, ``Height``, ``FWHM G``, ``FWHM L``
   The line's centre, its height above the background, and its Gaussian
   and Lorentzian widths. The FWHM in the table is that of the whole line.
``Doublet``
   A spin–orbit partner: the same line ΔE higher (toward higher binding
   energy: on a kinetic-energy axis ΔE is negative) with **Ratio** times its
   height. With equal widths that is also the ratio of the areas: 1:2 for p,
   2:3 for d, 3:4 for f levels.
``Widths``
   **As C1** gives this component the widths (and asymmetry) of another
   one: the usual constraint for chemical states of one element, measured
   with one resolution. A width that C1's shape does not have (the FWHM L of
   a Voigt line with the widths of a Gaussian) stays the component's own.
   The list leaves out the components that take their
   widths from this one, and edge steps (which have none); with none left
   to choose, it does not show.
``Handle``
   The circle at the top of each component on the graph: drag it to move
   the component or change its height (a fixed value stays).

Background
----------

``Shirley``
   Fitted with the peaks: offset + k × the area of the peaks on the low
   background side (an "active" Shirley). Offset and **Shirley k** are fit
   parameters and can be fixed. The area is that of the fitted lines over the
   whole fit range, also where points are missing.
``Linear``, ``Constant``, ``None``
   Fitted with the peaks: a line, a level, or nothing.
``Shirley (data)``, ``Tougaard (data)``
   From the data in the fit range, as **Background...** calculates them; they
   stay fixed during the fit. They hang on the mean of a few points at each
   end, **Edge average** (3 to start with): for a weak line on a high
   background the noise there can change the area several times over, and the ±
   do not include it. An energy measured more than once counts as one point,
   the mean of its readings. Take more points for a weak or noisy line, as long as
   they do not reach the lines; better still, take **Shirley**, which is
   fitted. The text under the graph says when the
   background did not converge, or when the ends make the areas uncertain by
   more than 10 %.
``Edge steps (points)``
   For XAS: steps through the pre-edge, edge and post-edge points, fixed in
   the fit (below).

Shirley and Tougaard backgrounds grow toward high binding energy, which the
**Axis** tells. When the name of the axis does not say which energies it has
(``Energy (eV)``), this window takes binding energies, and says after a fit
with such a background when it is higher at the low energies, as over kinetic
or photon energies: choose them under **Axis** then. **Background...** takes
the end of the curve with the higher background for the high binding energies,
unless you choose under **Energy axis** there.

XAS: edge steps and normalization
---------------------------------

.. figure:: _static/manual/peak-fit-xas.png
   :alt: Peak fitting of an Fe L₂,₃ spectrum on edge steps through four points.
   :width: 720px

   (1) the **Edge steps (points)** background, (2) its points, (3) a point
   on the graph, (4) the edge points on the rises, (5) Find inflection
   points, (6) the normalization.

With **Photon energy (XAS)** the background is **Edge steps (points)**: the
absorption edge as arctan (or erf) steps through points you place, as in
the XMCD sum rules (:doc:`how_to_sum_rules`).

``Points``
   **Pre-edge**, the edges (**L₃** and **L₂**, **M₅** and **M₄**, or one
   **Edge** for a K spectrum) and **Post-edge**. The steps pass through the
   level of the data at the pre- and post-edge points (the mean within ±
   **Average**); the edge points are the centres of the steps, best on the
   inflection points of the rises: **Find inflection points** puts them
   there. Drag the points on the graph or type them: points put by hand
   stay when the fit range changes, also outside it (a range on the
   pre-edge peaks, say). The steps stay fixed in the fit: the peaks are
   fitted on them.
``Edges``
   **L₃, L₂ (2 : 1)**, **M₅, M₄ (3 : 2)** or **One edge (K)**, guessed from
   the energies at which the spectrum rises (the L edges of Sc lie on N K and
   are taken for it: choose **L₃, L₂ (2 : 1)**); **Step**, **Width** and the
   height ratio shape the steps.
``Normalize: edge step = 1``
   With edge steps: 0 at the pre-edge point and 1 at the post-edge point, so
   spectra from different areas compare. With another background: a line
   through the pre-edge region (blue) is subtracted and the result divided
   by the edge step at E0 (the steepest rise), from a line through the
   post-edge region (green); drag the regions. The pre-edge region starts as
   the first 15 % of the range, but ends at least 1.5 eV before the steepest
   rise. The edge step is shown with its error. The ± of the fitted heights
   do not hold that error, and the text under the graph says how large it is:
   it changes all heights of a spectrum alike, so it counts when you compare
   the heights of two spectra, not those of two lines of one. A line in the
   warning colour says when the step is hardly more than that, when the spectrum comes out
   upside down (the level after the edge is below the one before it, on a
   background that falls), or when it ends below 0. In that case the pre-edge
   line is too steep: a region of 2 or 3 eV cannot carry a line over a whole
   scan, so start the scan earlier, or normalize with the points.
``Flat pre-edge: take its mean, not a line``
   For a short scan: the mean of the blue region is subtracted instead of a
   line. It is right when the background is flat; on one that falls, take the
   line and start the scan earlier. The edge steps and heights differ from
   those with the line (for a short scan often by a quarter or more), so do not
   mix the two in one comparison: the saved fit says which it was
   (``pre_edge_flat``), and so does the table of a set.
``+ Step``
   An arctan or erf step as a fitted component, at the steepest rise.
``Templates``
   **L₂,₃ edge** (steps 2 : 1 through four points and a peak on each white
   line), **M₄,₅ edge** (3 : 2) and **K edge** (a step through three points
   and one peak). The table lists the steps with their heights.

Your own templates: build a model, then **Templates > Save as template…**.
A template keeps the components, their shapes, links and fixed values, and
the background, so the next spectrum of the same level starts from them. Its
energies are converted for a spectrum in another unit (keV for eV). It sets the
**Axis** only where the curve's axis name does not say which energies it has;
one made on an axis named (or set to) kinetic energy is not applied to a
spectrum in binding energy, nor the other way round.

Results
-------

``Copy table``
   The table, tab separated, for a spreadsheet.
``Export``
   A CSV file: the table as comment lines, then x, the data, the fit, the
   background and every line on its background.
``Save fit``
   The fit, the background and every component (on its background) as
   profiles in the Data Browser (the fit opens), each with the model, the
   values with their errors, the statistics and the normalization under
   ``pyathina_peak_fit``. A spectrum loaded from a file (an Igor wave, say)
   gives profiles like itself, its axis and units kept, with the fit under
   ``pyathina_profile_operation``. Areas are those inside the fit range;
   Area % is each line's share of all peak areas (steps have none).

The statistics line gives the number of points, of free parameters, the
residual standard error (RSE: the typical size of a residual) and R².

.. _calibrate:

Energy calibration (Calibrate)
------------------------------

**Calibrate** in the toolbar shifts the energies so that a fitted line sits
at its reference energy, or the Fermi edge of a metal at 0 eV binding
energy:

``Reference``
   A line of athina's XPS table (the lines of the fit first, then Au 4f7/2,
   Ag 3d5/2, Cu 2p3/2 and C 1s) at the table's binding energy; type the
   value your lab uses over it. A doublet called "Fe 2p" has its Fe 2p3/2 at
   its position, and is offered as that. **Fermi edge** fits the edge in the data of
   the fit range (a step broadened by a Gaussian on a sloping density of
   states) and puts it at 0 eV; its ± is found as those of a fit (step 5
   above), and the line below says when it is too small. That is so for a
   spectrum taken through an image of the dispersive plane, where an electron
   lights several energies. Where the name of the axis does not say which
   energies it has (``Energy (eV)``, ``E − E_F (eV)``), the end of that range
   with clearly more intensity is the occupied side; where the two ends are
   alike, the low end for ``E − E_F`` and the high one else. A flat curve,
   a straight line or noise has no edge, and nothing is shifted; nor is a step
   one that lies at the end of the range or is wider than all of it. (Smoothed
   noise, or a slightly bowed background, can still pass for one: look at the
   width and the line below.)
   On a kinetic-energy axis, type the energy the line should have.
``Line in the fit``
   The fitted line that should sit there (run the fit first).
``Shift``
   Reference − fitted, added to every energy.
``Apply to``
   **This spectrum**: the energies of this window. **Every spectrum of its
   dataset**: the energy axis of the dataset the spectrum comes from (the
   image stack of a Z profile, or a saved profile) moves, so every profile
   and fit made from it agrees; the open fits of that dataset move along.
   **Every open fit**: every Peak fitting window, for spectra measured with
   one calibration; a spectrum on a kinetic-energy axis (or on ``E − E_F``)
   moves the other way than those on a binding-energy axis, since a line
   0.6 eV lower in binding energy is 0.6 eV higher in kinetic energy. The energies of an XPS profile
   come from its energy scale: calibrate those with its work function.
``Keep the shift in the dataset's metadata``
   Notes the shift, the reference and the fitted line under
   ``pyathina_energy_calibration`` in the metadata of the datasets of the
   spectra it moves (always when the dataset's axis moves; its History has
   the operation too).

The shift is one step of the window's history: **Undo** (⌘Z, or **Edit >
Undo** with the window in front) takes it back, the dataset's axis and the
note too; the other windows it moved take theirs back with their own Undo, and
with it the note in the dataset of their spectrum.
(A dataset whose energies were given another unit since, or kinetic for
binding energies, with **Change Scaling…** or ``SetScale``, stays as it is; so
does one whose layers are no energies any more, after **Rotate axes**.)
**Save fit** keeps the shift with the fit (``energy_shift``).

A Z profile with a scale of its own (**Set scale**) is not on the energies of
its stack, so **Every spectrum of its dataset** is off for a fit of it. To
move the stack, take that scale off first (**Set scale > Use source scale**)
and open the fit again.

The same holds for a fit that was open when its dataset was given other
energies (**Change Scaling…**, ``SetScale``) or other points (``DeletePoints``
at the start, where the others move up): it stays on the old ones, so it
cannot move the dataset, and it is left where it is when the dataset is moved
from another window. The status bar says so. Open the fit again.

.. _calibrate-profile:

Without a fit: **Process ▾ > Calibrate energy…**
   A Z profile or a saved spectrum on an energy axis opens the same dialog
   from its **Process ▾** menu. There is no fit there, so **Line in the
   data** lists the lines athina finds in the curve: one Voigt fitted to
   the most prominent peak whose centre is within ± 3 eV of each reference
   line of the table (Au 4f7/2, Ag 3d5/2, Cu 2p3/2, C 1s), on a Shirley background, and
   the strongest peak of the curve. **Fermi edge** is fitted in the part of
   the curve the graph shows: zoom to the edge first. The shift moves the
   energy axis of the dataset (the image stack of the Z profile, or the
   saved spectrum) and the open fits of it, noted in its metadata; ⌘Z or
   **Edit > Undo** in that window takes it back while it is the window's
   last step (after a zoom, ⌘Z goes back through the views first). An XPS
   profile takes its energies from its energy scale: calibrate those with
   its work function. A Z profile with a scale of its own (**Set scale**)
   says how to take it off first.

.. _fit-maps:

Fit maps
--------

**Fit maps** in the toolbar fits the window's model in every pixel of an
energy stack: maps of where each chemical state is, and how much of it.
Each pixel starts from the window's fit (run it first); only what is ticked
under **Free in each pixel** may change there, and what is fixed in the window
(**Fix**) stays fixed.

``Stack``
   The image stacks with at least three energies in the fit range (of the
   same kind: no stack on binding energies for a fit on kinetic ones). Energies in
   another unit, meV or keV, are converted to that of the fit; complex values are not offered. The
   stack of the window's Z profile comes first. The energies must determine
   what is free: at least as many as there are free values, and some on every
   line, with free positions or widths two or more. (One energy on a line gives
   its height at a known place, but not both.) Otherwise no maps are made, and
   the message says why. Where only some pixels have no values on a line, or only on its far tail
   (its height would be more than ten times as unsure as with all energies), that
   line and every area % stay empty there, and the message counts these pixels.
``Binning``
   The mean of b × b pixels: less noise, fewer spectra to fit (the finest
   binning with at most 16 384 spectra to start with). Camera pixels without
   a value are left out. Where they are not the same ones at all energies (the
   rim after a drift correction), uneven light between them can pass for a line
   that no pixel has: the status bar counts these pixels of the maps.
``Leave out``
   Pixels whose mean signal in the fit range is below this share of the
   brightest pixel's (no sample, a shadow) stay empty. Hot pixels do not
   count: when the brightest has more than twice the signal that 99.5 % of the
   pixels stay below, the share is taken of that.
``Free in each pixel``
   **Heights** and **Background** (its offset, slope or Shirley k) to start
   with: then, unless the Shirley k is free, every pixel is solved at once
   by linear least squares, in seconds. **Positions** (within ± the window
   given) and **Widths** fit each pixel on its own: slower. A background
   from the data (Shirley or Tougaard of the data, edge steps through
   points) is made from each pixel's own spectrum. The pixels are fitted
   as measured: for a normalized XAS spectrum choose a Linear, Constant,
   None or Edge-steps background (Shirley ones are refused there). With the
   first three, **Background** then frees a line in each pixel, also when the
   window's is fixed: every pixel has a pre-edge line of its own.
``Maps``
   The area of each line (a doublet's two lines together, over the fit
   range), its share of the area of all peaks (%), its position (with free
   positions) and the fit quality (the residual standard error; empty where a
   pixel has only as many energies as free values, since the fit then goes
   through every point). There is no %
   where one line is above 0 and another below. The area of a line that is
   above 0 in the window is never below 0, so the mean of a state over a region without it is a little
   above 0: bin first, or look at the median. A position that ran to the end
   of its ± window is no measurement, nor is one that the data do not tell
   within that window (**± —** in the window of the fit: a weak line, or a
   window that is small for the noise): that pixel stays empty in the position
   map, and the message counts it.
``Save in``
   The new folder, in the current one (a number is added when the name is
   taken).

**Try 20 pixels** fits 20 of the pixels that would be kept, spread over the
image, and says how long all of them would take and their area %. **Fit
all** runs in the background (**Window > Background Tasks**); each map keeps
the model, the settings and how many pixels were fitted. The message at the
end counts the pixels that did not converge, those with a position or width at
an end of what it may be, and those whose Shirley or Tougaard background of the
data hangs on noise. When the window's
spectrum was calibrated (:ref:`calibrate`), the stack's energies are moved
the same way.

.. _spectrum-sets:

Sets of spectra
---------------

The blue bar under the toolbar steps through a **set**: spectra that are
fitted the same way. athina finds two kinds in the Data Browser:

* the **areas of one image**: two or more Z profiles saved from areas
  (rectangles, ellipses, polygons, points) of one image stack, such as the
  ROIs of one XPEEM stack ("Au4f · 6 areas");
* the **spectra of one folder**: two or more spectra directly in one
  folder, such as the same core level of several samples ("root/Fe · 4
  spectra"). Line profiles and the curves of Save fit and of the sum rules
  are not spectra of a set.

The spectra of a set are in name order (ROI 2 before ROI 10). Choose a set
in **Set**; ◀ and ▶ step through it. The model goes along to each spectrum
as its start; a spectrum that was fitted shows its own fit again. The axis,
the normalization (XAS) with its regions and the energy shift of
**Calibrate…** belong to each spectrum: one shown for the first time takes
the axis and the normalization of the one before, made again on its data,
and keeps its own from then on. (A spectrum on kinetic energies among those on
binding energies, by the names of their axes, is on its own axis, and **Fit
all** leaves it out: the model's lines are elsewhere there.) Undo belongs to the spectrum shown: it
starts afresh on the next.

A spectrum changed in the Data Browser while it is fitted (a point edited, a
new scale) does not change in the window: a line under its name says so, and
so does the record of what is saved (``source_values``). To fit the new
values, open Peak fitting on it again, or show another spectrum of the set
and this one again: its last fit is the start then.

``Fit all with this model``
   Fits every spectrum of the set from the model shown: its values, what is
   fixed, the fit range and the normalization. The energies of the model are converted for
   a spectrum in another unit (keV for eV). The spectrum shown gets its
   fit as one step (Undo takes it back). **Stop** in the progress ends it
   after the spectrum it is on.
``Results of the set…``
   The last fit of each spectrum, one row each: the position (±), FWHM,
   area and area % of every line, RSE and R², and why a spectrum was not
   fitted. **Run fit** on a spectrum of the set updates its row; the
   spectrum shown is in bold, and a double-click shows another. With the
   normalization by points, a spectrum that ends more than one step before the
   pre- or post-edge point has no level there and is not fitted; the others are
   normalized all the same. A fit made
   before its spectrum was changed has a note, until that spectrum is fitted
   again. With spectra in eV and in keV in one set, the note of each row names
   the unit of its position, FWHM and area. **Copy
   table** and **Export…** (CSV, all digits).

**Save fit** saves the fit of the spectrum shown beside that dataset, as
usual. In a narrow window the buttons read **Fit all** and **Results…**.
The set follows the Data Browser: a spectrum added or removed joins or
leaves it. The sum rules (:ref:`sum-rules-sets`) and the 1D operations
(:doc:`how_to_operations`) have the same bar.

.. _quantify:

Atomic % (Quantify)
-------------------

**Quantify** in the toolbar (or ⌘K, "atomic") opens one window over the
fits of every open Peak fitting window and every fit saved in the Data
Browser with **Save fit**: the core levels of a sample are usually measured
as separate spectra, each fitted in its own window. A saved fit whose
window is still open is listed once, as the window has it now; when that
window is closed, what was typed for it stays with the saved fit. A fit
saved again from the same window, with another background say, is listed as
it was saved last; the fits of other lines of a survey spectrum, made one
after the other in one window, are all listed, and a line that was fitted there
again counts once. The window follows the fits as they are run, saved, closed
or removed. Fits with **Axis** on XAS are not listed: no cross section here
turns the area of a white line into a number of atoms.

One row per fitted line (a doublet's two lines are one row); the element
and the level come from the name of the component ("Fe 2p3/2", "O 1s
(OH)"), as **+ Element…** names them:

``Area``
   The area of the line inside the fit range (a doublet: both lines; a line
   whose position lies outside the range is left out, here and in σ; of a
   doublet named by its subshell, "Fe 2p", the line is 2p3/2 and the
   partner 2p1/2). On an axis in keV or meV it is given in eV, as
   the others.
``σ``
   The cross section, from athina's XPS table (:doc:`xps_reference`):
   **Yeh–Lindau (photon energy)**, the photoionisation cross sections at the
   photon energy (synchrotron light), or the **Al Kα table**, the
   sensitivity factors of a lab source, relative to C 1s. The photon energy
   is each fit's own when its spectrum has one (the energy scale of an XPS
   profile, or ``Photon Energy`` or ``hv`` in the metadata of its image or
   profile), else the one typed **at hν**.
``÷ I₀``
   Divides the areas of that spectrum: its photon flux, or its dwell time.
``Area / σ``, ``At %``
   The amount of atoms, and its share of all the lines counted.

The line under the table adds up the lines of each element (its chemical
states). Double-click **σ** or **÷ I₀** to type your own (it shows in bold;
clear it to go back to the table's; a σ typed in Mb counts with Yeh–Lindau
only, one relative to C 1s with the Al Kα table), and untick a line to leave
it out, for instance when an element was measured at two core levels, when the
two lines of a doublet were fitted as a component each (Fe 2p3/2 and Fe 2p1/2:
either gives all the atoms), or when one level is in several fits (two
samples, or a spectrum fitted in a second window): a line under the table
points out all three. It also names the fits that did not converge, open or
saved, as long as a line of them is counted: their areas can be far off. With a
counted area below 0 there is no atomic %, and the window says which line it is. A line without σ (a satellite, a component named
"Peak 1") is not counted until you type one. **Copy table** and **Export…**
give the table and the totals. The transmission of the analyser and the mean
free path of the electrons are not included: type a σ that includes them when
they matter.
