.. _magnetization-map:

Magnetization maps: its direction in every pixel
================================================

One XMCD image shows only the part of the magnetization that lies along the light. A
domain that points across the light looks like one without magnetism. With the light from
three or more directions athina calculates the whole vector in every pixel: its direction,
its size in the plane of the surface, and the part that points out of it.

You prepare the XMCD images, as for an XMLD map (:doc:`how_to_xmld_map`), and athina fits
them:

1. Make one stack of finished XMCD images that lie on each other, with one layer for each
   direction of the light (:ref:`magnetization-stack`).
2. Select it, then **Analysis > Magnetism > Magnetization Map…**
3. Give the direction of the light on each image, and its angle above the surface.
4. Look at the three answers, then **Save Maps**.

Try it with made-up data whose answer is known: **File > Open Example Experiment**, folder
7 (:doc:`first_steps`).

.. _magnetization-stack:

What you prepare
----------------

**Measure** both helicities with the light from at least three directions, at a small angle
to the surface. Most often the sample is turned under the light, which stands still. Five
directions evenly round the circle (0°, 72°, 144°, 216°, 288°) are a good choice:

* two are not enough: a domain that points out of the surface would look like one in the
  plane;
* three give a map, but nothing can check it;
* with four a mistake shows, with five athina can also say in which layer it is.

**Then, in athina:**

1. Calculate the XMCD of each direction (:doc:`basics/xmcd`). Take the two helicities in the
   same order each time. The XMCD must be zero where nothing is magnetic: **Zero in ROI** in
   **Interactive XMC(L)D…** does that.
2. When the sample was turned, turn each image back by the same angle: **Image > Geometry >
   Rotate Image…**, or ``RotateImage`` in the console. The images must be mirrored alike, all or none.
3. A turned image is larger. Give all images the same size: **Image > Geometry >
   Equal Lateral Dimensions…** with **Both ends**.
4. Put them into one stack: **Actions > Make stack**.
5. Lay the layers on each other. Marks such as dust show in the brightness, but not in the
   XMCD. So make a second stack, of the brightness, with the same turns and the same size.
   Correct its shifts with **Manual drift** (in the drift panel, D) on one mark. Then click
   this stack in the Data Browser, bring the XMCD stack to the front, and press **Apply saved**
   (:doc:`how_to_operations`). **Graph > Overlay** shows whether two images lie on each other.
6. A layer that was moved repeats its edge pixels: that rim shows no sample, and the map can
   be wrong there. Crop it: draw a region, then **Image > Geometry > Partition…**,
   **Every layer**.

You can do any of these steps elsewhere. athina needs only the finished stack. A pixel that an
image does not show, such as the corners of a turned one, must be empty (NaN). athina leaves them
empty; other programs often write 0, which counts as an XMCD of zero.

.. _magnetization-light:

The direction of the light on each image
----------------------------------------

athina needs the direction in which the light **travels, as you see it on the image**: 0° is
to the right, 90° up, 180° to the left. It counts anticlockwise. Shadows help: the light goes
from a particle to the dark end of its shadow.

**The sample was turned, and the images were turned back.** The light's direction is glued to
the image and turns with it. So add the angle by which you turned the image back. In this
example the light goes to 30° on the images as they were taken, and the sample was turned
anticlockwise:

.. list-table::
   :header-rows: 1
   :widths: 10 28 32 30

   * - Layer
     - Sample turned to
     - Image turned back by
     - Light on the image
   * - 1
     - 0°
     - 0°
     - 30°
   * - 2
     - 72°
     - −72°
     - 30° − 72° = −42°
   * - 3
     - 144°
     - −144°
     - 30° − 144° = −114°
   * - 4
     - 216°
     - −216°
     - 30° − 216° = −186°
   * - 5
     - 288°
     - −288°
     - 30° − 288° = −258°

In the window this is **First direction** 30° and **step** −72°. When the sample turns
clockwise on the images, the images are turned back anticlockwise, and the step is +72°.
The angle of the sample stage is not the direction of the light: it often counts the other way.

**The light itself was turned**, and sample and camera stood still: the direction in each
image is that of the light, and no image is turned.

In the console, with the images ``x0`` … ``x288`` of 1000 × 1000 pixels, which lie on each other
once they are turned:

.. code-block:: python

   angles = [0, 72, 144, 216, 288]
   back = [RotateImage(x, -a) for x, a in zip([x0, x72, x144, x216, x288], angles)]
   same = [Crop(b, (b.shape[-1] - 700) // 2, (b.shape[-2] - 700) // 2, 700, 700) for b in back]
   Co_xmcd = MakeStack(same, [30 - a for a in angles], "deg")
   MagnetizationMap(Co_xmcd, grazing=16)

The window
----------

.. figure:: _static/manual/magnetization-map.png
   :alt: The window Magnetization Map with its table, the settings, a layer with the arrow of the light, and the three answers.
   :width: 100%

   (1) The layers, (2) the directions of the light, (3) its angle, (4) what is shown,
   (5) the light on this image, (6) the three answers.

**The table** has a row for each layer. Its tick says whether the layer is used. ↑ and ↓ step
through the layers: the orange arrow shows the light on each. ``Contrast`` compares the XMCD of
a layer with what the others ask for. 1.00 is right. −1.00 means that the two helicities were
exchanged in it. It needs four layers or more.

``First direction``, ``step``
   The light on the first image, and what is added from layer to layer. They start from the z
   axis of the stack when it is in degrees or radians. Check that it holds the direction of the light, and
   not the angle of the sample.

``List each``
   One direction for each layer, when they are not evenly spaced. You can also double-click a
   direction in the table.

``Above surface``
   The angle between the light and the surface, above 0° and below 80°.

``Bright: m points``
   Where the XMCD is positive, does the magnetization point along the light, or against it?
   That depends on the order of the helicities, and it is the other way round at the L₂ edge
   than at the L₃ edge. The choice turns every arrow round, and up into down.

``Leave out``
   Pixels whose direction is known worse than this stay empty.

**Show** has the XMCD layers, the direction, the size in the plane, the part out of the plane,
and the misfit: how far the layers of a pixel are from the fit, in units of the noise.

**The three answers.** A green tick is good, orange means look at it, and black means that
nothing can check it. Saving with an orange answer asks once.

* **Do the directions suffice?** Orange when they cover only a part of the circle, so that the
  noise becomes more than twice as large as all round.
* **Does the wave fit?** The misfit in units of the noise: 1 is right, more than 1.5 is orange. An
  orange answer names the layer that does not fit, if that can be told. The layers are compared in
  the pixels that have a value in all of them. Where there are no such pixels, the layers that most
  pixels have together are compared, and a layer without any value is left out.
* **How well is the direction known?** The error of the usual pixel. That of every pixel is in
  the map ``angle_error``. With four layers or more it follows the misfit. With three it comes from
  the fine structure of the images alone, and is too small for smoothed images.

What is not checked
-------------------

**athina takes the images as they are.** The map can look fine and still be wrong when

* **the images do not lie on each other**: then the domain walls get a false magnetization;
* **a constant is added to all XMCD images**, because the zero is off: it looks like
  magnetization out of the plane. At 16° above the surface 1 % XMCD too much looks like 3.6 %;
* **all directions of the light are wrong by the same angle**: it turns all arrows;
* **they count the wrong way round**, or some step mirrored the images and not the directions: up and
  down on the image are exchanged in every arrow, and all fits. A vortex no longer goes round;
* **bright is along the light, and not against it**, or the other way round: it turns every arrow round;
* **every second layer has the helicities exchanged, with a layer every 90°**: that gives a mirrored
  map which fits, when nothing points out of the plane. A layer at another angle, such as 45°,
  shows the mistake.

Before a map goes into a paper, check it against a domain whose direction you know. In a square
with a closed flux the arrows must go round: along all four edges, each on from the one before. Arrows
along the edges that meet head to head in a corner mean that the directions count the wrong way
round. Whether bright is along the light or against it, the square does not show.

How it is calculated
--------------------

The light goes along φ on the image and comes in at the angle γ above the surface. In every pixel
athina fits the XMCD of all layers by linear least squares:

.. math::

   \mathrm{XMCD}_i = m_x \cos\gamma \cos\varphi_i + m_y \cos\gamma \sin\varphi_i - m_z \sin\gamma

:math:`m_x` is to the right, :math:`m_y` up on the image, and plus :math:`m_z` points out of the
surface. For "against it" the right side changes its sign. A pixel without a value (NaN) in some
layers is fitted from the others, as long as three different directions are left. The map is in
units of the XMCD. It shows the magnetization where the XMCD is proportional to it, as in Co and
Fe.

What is saved
-------------

**Save Maps** makes a folder, for the stack ``Co_xmcd`` the folder ``Co_xmcd_magnetization``:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Dataset
     - What it holds
   * - ``Co_xmcd_m_angle``
     - The direction on the image, −180° to 180°, anticlockwise from the right. Empty where it is
       not known
   * - ``Co_xmcd_m_inplane``
     - The size in the plane, as XMCD: 0.05 is 5 %
   * - ``Co_xmcd_m_out``
     - The part out of the plane, plus is out of the surface
   * - ``Co_xmcd_m_angle_error``
     - How well the direction is known, in degrees

**Analysis > Magnetism > Domains > Arrow Map…** draws the directions, longer where ``m_inplane`` is larger, and the
drawing tools (**⌘T > Color wheel…**) add the key to the colors (:doc:`how_to_xmcd_domains`).

The history of each map keeps the stack, the settings and the answers. **Select a saved map and
choose Magnetization Map… again**: the window opens with these settings. Maps of athina 1.63.0 to
1.65.0 were made from two stacks, one for each helicity. They stay as they are, but their window
does not open any more.

**To Console** writes the command for the map you see:

.. code-block:: python

   MagnetizationMap(Co_xmcd, [30, -42, -114, -186, -258], grazing=16)

It prints the three answers and stops when one is orange, unless you add ``anyway=True``
(:doc:`console_guide`).

See also: :doc:`basics/xmcd` · :doc:`how_to_xmld_map` · :doc:`macros`
