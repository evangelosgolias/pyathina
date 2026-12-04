.. _peak_fitting:

Peak fitting: XPS core levels and XAS edges
===========================================

**Peak fitting** fits a spectrum with peaks, edge steps and a background:
chemical states in an XPS core level, or the white lines and the edge step
of an absorption spectrum. In a Z, line, XPS or saved profile window,
choose **Process ▾ > Peak fitting…**; or activate the window and press
**Peak fitting...** in **Operations > 1D data processing** (or ⌘K,
"peak"). The window fits that curve; the curve itself is not changed.

.. figure:: _static/manual/peak-fit.png
   :alt: The peak fitting window with an Au 4f doublet and a second state.
   :width: 720px

   (1) Run fit, Undo and Redo, (2) the energy axis, (3) the background,
   (4) adding peaks, element lines, steps and templates, (5) a component,
   (6) its handle on the graph, (7) the fit range, (8) the residuals and the
   table.

Work through it in this order:

1. Check the **Axis**. Binding energy runs from high to low; there the
   Shirley background and the tail of a metal line grow toward high binding
   energy. Kinetic energy runs the other way. **Photon energy (XAS)** adds
   edge steps and the normalization. The axis is set from the curve's axis
   name; change it if that guessed wrong.
2. Drag the edges of the **fit range** (the dashed lines) around the
   peaks: only the points inside are fitted, and the background starts at
   its ends.
3. Add the components. **+ Peak** puts a peak where the data rise most
   above the model, with its height and width from there: press it once per
   peak you see. **+ Element…** adds a core level from the XPS table at its
   binding energy, as a doublet for p, d and f levels (Fe 2p3/2 and 2p1/2:
   13.1 eV apart, 1:2). Check the table's values against your reference:
   chemical shifts move the lines, and splittings differ by a few tenths of an
   eV between tables.
4. Set what is known and fix it: type a value and tick **Fix**. Typical:
   the doublet's **ΔE** and **Ratio**, or a position from a reference.
5. Press **Run fit** (⌘↩). The free values change, each with its error
   (± one standard deviation from the fit), and the table shows positions,
   heights, widths and areas.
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
   with one resolution.
``Handle``
   The circle at the top of each component on the graph: drag it to move
   the component or change its height (a fixed value stays).

Background
----------

``Shirley``
   Fitted with the peaks: offset + k × the area of the peaks on the low
   background side (an "active" Shirley). Offset and **Shirley k** are fit
   parameters and can be fixed.
``Linear``, ``Constant``, ``None``
   Fitted with the peaks: a line, a level, or nothing.
``Shirley (data)``, ``Tougaard (data)``
   From the data in the fit range, as **Background...** calculates them; they
   stay fixed during the fit.

XAS: steps and normalization
----------------------------

With **Photon energy (XAS)**:

``Normalize: edge step = 1``
   A line through the pre-edge region (blue) is subtracted and the result
   divided by the edge step at E0 (the steepest rise), taken from a line
   through the post-edge region (green): 0 before the edge, 1 after it, so
   spectra from different areas compare. Drag the regions.
``+ Step``
   An arctan or erf step at the steepest rise.
``Templates``
   **K edge**: one step and a white line. **L₂,₃ edge**: the L₃ and L₂ white
   lines and two steps, 2:1, under them (fixed at the two white lines, as in
   the XMCD sum-rule analysis); unfix them to fit their positions.

Your own templates: build a model, then **Templates > Save as template…**.
A template keeps the components, their shapes, links and fixed values, and
the background, so the next spectrum of the same level starts from them.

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
