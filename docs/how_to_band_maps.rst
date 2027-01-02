Band maps: sharper bands and momentum axes
==========================================

Three tools for photoemission band maps (intensity against energy and angle or
momentum): make broad bands visible, put angles on axes of momentum, and cut a
map along a path through its high-symmetry points.

Second derivative and curvature
-------------------------------

**Image > Filters > Second Derivative…** works on the active image or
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
   is mostly noise. Two or three passes come near a Gaussian. A box of an even
   number of pixels is centred too (its two end pixels count half).
4. For a curvature, set the **Curvature factor**: ``C₀`` is this factor times
   the largest squared slope. A small factor gives sharp lines and more noise;
   a large one comes near the second derivative.
5. Watch the **Preview**, then press **Apply**.

Good to know
~~~~~~~~~~~~

* Remove hot pixels before a curvature: a single one can have the largest slope
  of all. ``C₀`` is far too large then, and the result is only the second
  derivative. The dialog, the message after **Apply** and the history say when
  one pixel sets ``C₀``, and which.
* **Result** is a new dataset (``map_d2``, ``map_curv``, ``map_curv2d``,
  ``map_lap``), shown at once; the map stays. **This dataset, with a backup**
  replaces it instead.
* **Bands bright** multiplies the result by −1: a peak has a negative second
  derivative.
* The one-axis methods use the axis' own units, also on an uneven axis: the
  second derivative along an energy in eV is per eV². An axis that holds one
  value twice has no step there and is refused, and so is one that turns back (a scan
  up and down again): crop it to one way first. The two-axis methods take
  derivatives per pixel (on an uneven axis per mean step), so that an energy
  and a momentum weigh alike. Where the steps are finer than the others, the
  noise counts more: smooth it, or measure longer there.
* For the two-axis methods, points much closer together than the steps beside
  them (within a quarter of a step) are one place, read several times: an energy
  that creeps to its value, or readings that scatter. They are averaged and all
  get the value of their place. An axis that turns back (a scan up and down
  again) is taken per pixel. The message after **Apply** and the history say so.
* The curvature is that of P. Zhang et al., *Rev. Sci. Instrum.* **82**, 043712
  (2011); the 2D form here gives both axes the same weight. ``C₀`` is taken
  over each layer; for a method along the layers it is taken over the whole
  dataset. The preview takes the same ``C₀`` as the result.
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
   E − E_F. The name of the axis chooses it where it says so; else it is the
   kind chosen last. For the last two give the **Photon energy** and the **Work
   function**: ``Ekin = hν − φ − E_B`` or ``hν − φ + (E − E_F)``.
2. **Angle**: the axis of the angle along the analyser's slit, and the angle of
   **normal emission** on it.
3. **Second axis**, for a stack: **None**; **A second angle: the sample
   tilted** (a manipulator scan about the slit's direction); **A second angle:
   the deflector** (a Scienta DA30 map, ThetaX along the slit and ThetaY by
   deflection); or **The photon energy (kz)** with the **inner potential**. A
   second angle has its own normal emission.
4. Read the line **It reads**: the angles and kinetic energies the choices take
   from the data, and the k range they give. It turns red, with the reason,
   when an axis does not look like angles in degrees (another unit, or a span
   of a few degrees only), or when more than twice as many energies would lie
   above the Fermi level as below it (counted the other way). When the
   conversion cannot be made, the line says why and **Convert** is gray.
5. Press **Convert**. The result is a new dataset ``<name>_k``.

The formulas, with ``K = 0.5123167 Å⁻¹ eV^-½``, α the first angle and β the
second, both from normal emission:

.. list-table::
   :widths: 30 70

   * - One angle
     - ``k = K √Ekin sin α``
   * - Two angles, tilted sample
     - ``k₁ = K √Ekin sin α``, ``k₂ = K √Ekin cos α sin β``
   * - Two angles, deflector
     - ``k₁ = K √Ekin α sinc η``, ``k₂ = K √Ekin β sinc η``,
       ``η = √(α² + β²)``, ``sinc η = sin η / η``
   * - Photon-energy scan
     - ``k∥ = K √Ekin sin α``, ``kz = K √(Ekin cos² α + V₀)``

Good to know
~~~~~~~~~~~~

* The formulas are those of the ARPES packages erlabpy (its Type 1, Type 2
  and DA configurations at zero offsets) and, for the constant and kz, PyARPES;
  the deflector form is Y. Ishida and S. Shin, *Rev. Sci. Instrum.* **89**,
  043903 (2018). The signs of the k axes follow the angle axes: an axis that
  runs the other way on your instrument stays mirrored.
* Tilt and deflector differ by a few percent at 15° and more. Manipulator
  offsets other than the normal-emission angles (a sample turned about its
  normal, a polar offset during a deflector map) are not taken into account.
* Before 1.42.1 the tilted form had its cosine on the other axis
  (``sin α cos β``, ``sin β``): a difference of the same few percent.
* The k axes are even and the same for all energies: at lower energies the
  measured angles reach less far, so the edges of the result are empty there.
  **Points along k** sets how many points the first k axis gets; without it, as
  many as there were angles. A single angle at normal emission stays one point
  at k = 0.
* The k axes hold normal emission when it lies between two measured angles, also
  when no angle was measured there.
* No electron leaves the sample at 90° or more from normal emission. Where the
  two angles of a deflector map reach that together (``η``), as in the corners of
  a very wide map, the result is empty; the dialog, the message and the history
  say how large that part is.
* Each point of the result is looked up at the angle (and photon energy) it
  came from, linearly between the measured values. Outside them it is empty.
* Intensities are not rescaled for the change of the axes (no Jacobian).
* An angle axis counts in degrees unless its unit says ``rad``; **normal
  emission** is typed in degrees either way. An energy axis in ``meV`` or
  ``keV`` is read as such. Set units and scaling with **Data >
  Change Scaling…**.
* With two angles the k axes cover what was measured at every energy, the
  lowest included.
* kz needs binding energies or E − E_F: a kinetic energy alone does not say
  which state an electron came from when the photon energy changes.
* 4D data are not converted: extract the chunk first. The history of the
  result keeps every number you gave.

A path through the map
----------------------

In the :doc:`Slice viewer <basics/slice_viewer>`, **Draw path** cuts the map
along several segments, such as M–Γ–K–M:

1. Press **Draw path** and click the points in a view, one after the other.
   Double-click the last one, or press **Return**. **⌫** takes the last point
   back. (For a single straight line, press **Draw line** and drag.)
2. The **Line** page of the Profiles column shows the profile along the whole
   path and the plane under it, with a dashed mark at each point.
3. Type names for the points in the line above the graphs, with spaces between
   them (``M Γ K M``): they label the points in the view and the axes.

Drag a point to move it; click a segment to add a point there. Positions along
a path are the distance travelled from its first point. A saved profile or
plane keeps the points, their positions and their names.
