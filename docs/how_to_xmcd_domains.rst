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

``µ±3σ``
   When enabled, recalculates contrast from mean ± three standard deviations
   after updates. When disabled, the current histogram levels stay locked.

``Hist``
   Show or hide the histogram panel.

``Aspect 1:1`` and ``Tight display``
   Control figure geometry in the same spirit as normal image display windows.

``Show stats``
   Report average, standard deviation, and RMS values for ``w1``, scaled
   ``w2``, and the calculated XMCD image. If a rectangular ROI is active, the
   statistics use only that ROI.

``Save XMCD``
   Save the current result as a derived dataset with the factor, drift,
   optional warp metadata, and statistics snapshot.

Showing the sum image
---------------------

Press ``Show Sum`` to open an auxiliary image for ``w1 + w2``. It updates
interactively when the factor, drift, or warp state changes. Press the button
again to close the sum image.

Experimental affine warping
---------------------------

``Warp Image`` enables a three-point affine alignment workflow:

1. Press ``Warp Image``. A separate warp window opens showing ``w1``.
2. Move the three cursors to recognizable reference points.
3. Press ``Set Reference``. The button turns green and the same window switches
   to ``w2``.
4. Move the three cursors to the corresponding points on ``w2``.
5. pyAthina calculates the affine transform from the point pairs and updates
   the XMCD image live.

The warp always resamples from the original private ``w2`` image plus the
current keyboard drift, avoiding cumulative interpolation damage. If a
reference is already set, ``Restore`` returns the warp cursors to the reference
positions. To start over from scratch, close ``Warp Image`` and open it again.

Domain polar plots
------------------

Use ``Magnetism/Domains > Make domain polar plot`` when you have two
same-shaped maps:

``Polar-angle dataset``
   A map where each pixel stores an angle.

``Radius dataset``
   A map where the matching pixel stores the radial value to aggregate.

For each pixel pair, pyAthina bins the radius according to the angle. The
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
