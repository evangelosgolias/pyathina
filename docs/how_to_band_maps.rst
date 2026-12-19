Band maps: sharper bands and momentum axes
==========================================

Three tools for photoemission band maps (intensity against energy and angle or
momentum): make broad bands visible, put angles on axes of momentum, and cut a
map along a path through its high-symmetry points.

Second derivative and curvature
-------------------------------

**Image > Second Derivative and Curvature…** works on the active image or
stack.

1. Choose the **Method**:

   * **Second derivative** along one axis: a band, a peak along the energy,
     becomes a narrower line.
   * **Curvature (1D)** along one axis: ``C = f″ / (C₀ + f′²)^1.5``, sharper
     than the second derivative where the slope is large.
   * **Curvature (2D)** over two axes: for bands that run both steep and flat.
   * **Laplacian**: the sum of the second derivatives over two axes.

2. Choose **Along**: an axis, or a pair of axes for the 2D methods. The layers
   of a stack count as an axis, so a map with the energy along its layers is
   sharpened along the energy.
3. Set **Smooth first**: a box of that many pixels, run that many times, along
   the method's axes. Derivatives amplify noise; without smoothing the result
   is mostly noise. Two or three passes come near a Gaussian.
4. For a curvature, set the **Curvature factor**: ``C₀`` is this factor times
   the largest squared slope. A small factor gives sharp lines and more noise;
   a large one comes near the second derivative.
5. Watch the **Preview**, then press **Apply**.

Good to know
~~~~~~~~~~~~

* **Result** is a new dataset (``map_d2``, ``map_curv``, ``map_curv2d``,
  ``map_lap``), shown at once; the map stays. **This dataset, with a backup**
  replaces it instead.
* **Bands bright** multiplies the result by −1: a peak has a negative second
  derivative.
* The one-axis methods use the axis' own units, also on an uneven axis: the
  second derivative along an energy in eV is per eV². The two-axis methods take
  derivatives per pixel, so that an energy and a momentum weigh alike.
* The curvature is that of P. Zhang et al., *Rev. Sci. Instrum.* **82**, 043712
  (2011); the 2D form here gives both axes the same weight. ``C₀`` is taken
  over the whole dataset; the preview takes it over the plane it shows, so its
  contrast can differ a little from the result's.
* The preview shows the layer in the window, or, for a method along the
  layers, the cut through the middle of the other axis.
* A pixel without a value leaves its neighbourhood (the box and one pixel)
  without one. The ends of an axis repeat the edge value in the smoothing, and
  the two end points of a second derivative take their neighbour's value.
* The result has no units, and is no map of angles. Of complex data the part
  shown in the window is taken, into a new dataset.
* The history of the result keeps the method, the axes, the smoothing and the
  factor.

Angles to k
-----------

**Data > Convert Angles to k…** puts data measured against emission angles on
axes of momentum, in 1/Å. Select the image or stack in the Data Browser (or
have its window in front).

1. **Energy axis**: which axis holds the energy, and what kind it is: the
   kinetic energy, a binding energy counted positive below the Fermi level, or
   E − E_F. For the last two give the **Photon energy** and the **Work
   function**: ``Ekin = hν − φ − E_B`` or ``hν − φ + (E − E_F)``.
2. **Angle**: the axis of the angle along the analyser's slit, and the angle of
   **normal emission** on it.
3. **Second axis**, for a stack: **None**; **A second angle** (the tilt across
   the slit, with its own normal emission); or **The photon energy (kz)** with
   the **inner potential**.
4. Press **Convert**. The result is a new dataset ``<name>_k``.

The formulas, with ``K = 0.5123167 Å⁻¹ eV^-½``, α the first angle and β the
second, both from normal emission:

.. list-table::
   :widths: 30 70

   * - One angle
     - ``k = K √Ekin sin α``
   * - Two angles
     - ``k₁ = K √Ekin sin α cos β``, ``k₂ = K √Ekin sin β``
   * - Photon-energy scan
     - ``k∥ = K √Ekin sin α``, ``kz = K √(Ekin cos² α + V₀)``

Good to know
~~~~~~~~~~~~

* Check that the two-angle formula is the one of your instrument: it holds for
  a slit along the first angle and a tilt about the axis along the slit.
  Other geometries (a deflector, a rotation about the surface normal) need
  other formulas, which athina does not have yet.
* The k axes are even and the same for all energies: at lower energies the
  measured angles reach less far, so the edges of the result are empty there.
  **Points along k** sets how many points the first k axis gets; without it, as
  many as there were angles.
* Each point of the result is looked up at the angle (and photon energy) it
  came from, linearly between the measured values. Outside them it is empty.
* Intensities are not rescaled for the change of the axes (no Jacobian).
* An angle axis counts in degrees unless its unit says ``rad``. Set units and
  scaling with **Data > Change Scaling…**.
* kz needs binding energies or E − E_F: a kinetic energy alone does not say
  which state an electron came from when the photon energy changes.
* 4D data are not converted: extract the chunk first. The history of the
  result keeps every number you gave.

A path through the map
----------------------

In the :doc:`Slice viewer <basics/slice_viewer>`, **Draw path** cuts the map
along several segments, such as M–Γ–K–M:

1. Press **Draw path** and click the points in a view, one after the other.
   Double-click the last one, or press **Return**. (A drag draws a single
   straight line.)
2. The **Line** page of the Profiles column shows the profile along the whole
   path and the plane under it, with a dashed mark at each point.
3. Type names for the points in the line above the graphs, with spaces between
   them (``M Γ K M``): they label the points in the view and the axes.

Drag a point to move it; click a segment to add a point there. Positions along
a path are the distance travelled from its first point. A saved profile or
plane keeps the points, their positions and their names.
