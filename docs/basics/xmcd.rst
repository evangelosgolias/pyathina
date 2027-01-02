XMCD calculations
=================

The dichroism image **(w1 − w2) / (w1 + w2)** from two images taken with
opposite polarisation (XMCD) or two linear polarisations (XMLD).

.. figure:: ../_static/manual/magnetism-tab.png
   :alt: The Magnetism panel.
   :width: 560px

   The **Magnetism** panel (Window > Panels > Magnetism; its commands are
   also in **Analysis > Magnetism**): (1) **XMC(L)D**, (2) **iXMC(L)D**,
   (3) **Sum rules**.

Quick: XMC(L)D
--------------

1. Select the two images (or two stacks of the same size) in the
   :doc:`data_browser`.
2. Press **X**, or **XMC(L)D**. Choose which image is **w1** and which is
   **w2**.
3. The result ``xmcd`` (``xmcd3d`` for stacks) appears in the current folder.
   Stacks are combined layer by layer; of two energy scans in opposite
   directions, w2 is turned round, so that each layer is one energy. The
   status bar says so when the energies of the two differ by more than half a
   step, when their pixels have other sizes, or when their values or layers are
   in different units that are not converted (nA and pA, mT and T).

A **two-layer stack** works too: bring its window to the front and press
**X** — layer 0 is w1, layer 1 is w2, the result is ``<name>_xmcd``.

The result's **History** (:doc:`metadata`) says which images w1 and w2 were.

Interactive: iXMC(L)D
---------------------

Align and scale before saving. Needs two single images.

.. figure:: ../_static/manual/ixmcd.png
   :alt: The interactive XMCD window.
   :width: 100%

   Select two images and press **Shift+X**.

1. **Factor** — scales w2: (w1 − f·w2) / (w1 + f·w2).
2. **Zero in ROI** — finds the factor: drag the blue rectangle to a place without
   magnetic signal, and the result is zero there (:doc:`../how_to_xmcd_domains`).
3. **Drift px** — the arrow keys move w2 by this many pixels, as you see it.
   In a number field they move the cursor or step the value: type the number
   and press Return, and they move w2 again.
4. **Stats** — mean, spread and RMS of w1, w2 and the result (inside the
   ROI if you draw one).
5. **Save XMCD** — saves the result with factor, drift and statistics.

**Align** puts w2 on w1 by one feature. The two panes show w1 and w2 (as
the XMCD takes it), each with a crosshair, and their zoom is linked. Put
each crosshair on the same feature, dragging it or clicking the feature,
then press **Apply shift**: w2 moves so that its point meets w1's, by the
amount shown (Δx, Δy in pixels, to a fraction of a pixel). The shift adds
to the arrow keys' translation, which can refine it; **Restore** undoes
both. Both panes use w1's axes, pixel for pixel, as the XMCD pairs them.

Good to know
------------

* The arrow keys move a private copy of w2; the Data Browser images never
  change. **Restore** undoes the factor, the drift and the warp.
* **Show sum** opens w1 + f·w2 (f: the factor) for checking alignment.
* **Warp** (experimental) aligns with three point pairs in a window of its own:
  **Reference** takes the cursors' places on w1, **Apply Warping** keeps the
  warp of w2; closed without it, nothing changes.
* **Combinations**, **Split stack** and **Random sample** compute XMCD from
  many layers; **Domains** tools segment and fit the result
  (:doc:`../how_to_xmcd_domains`).
* **Fit XMLD map** turns a stack of XMLD images, one for each angle of the
  light's polarization, into a map of the domains' directions
  (:doc:`../how_to_xmld_map`).
* **Magnetization map** takes one stack of finished XMCD images, with a layer for each
  direction of the light: from three directions on they give the direction of the
  magnetization in every pixel (:doc:`../how_to_magnetization_map`).
* **Sum rules** turns two helicity spectra — two stacks over an area, or two
  z-profiles — into orbital and spin moments (:doc:`../how_to_sum_rules`).

See also: :doc:`../how_to_xmcd_domains` · :doc:`../how_to_xmld_map` ·
:doc:`../how_to_magnetization_map` ·
:doc:`../how_to_sum_rules` ·
:doc:`image_window`
