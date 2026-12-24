.. _magnetization-map:

Magnetization maps: its direction in every pixel
================================================

One XMCD image shows only the part of the magnetization that lies along the light. A
domain that points across the light looks like one without magnetism. Turn the sample
under the light, take the XMCD again, and you see another part. From three or more
azimuths athina calculates the whole vector in every pixel: its direction, its size in
the plane of the surface, and the part that points out of it.

.. admonition:: The one idea

   **The light's arrow is glued to each image. Turn the image back, and its arrow turns
   with it.**

   Lay all images on the first one. The sample then stands still, and the light goes round
   it. The XMCD of a pixel rises and falls once in a turn: it is largest where the light
   goes along the magnetization. This wave gives the direction, the size in the plane, and
   the part out of the plane.

.. admonition:: Before a map goes into a paper

   So far this tool was tried only on made-up images, whose answer is known, and not on
   measured ones. Check your map against a domain whose direction you know
   (:ref:`magnetization-unchecked`).

**In short**

1. Make two stacks, one for each helicity, with one layer for each azimuth
   (:ref:`magnetization-stacks`).
2. Select both, then **Magnetism > Magnetization Map…** athina lays the images on each
   other and calculates the map.
3. Step through the images: the sample must stand still, and the arrow must lie along the
   shadows. Shift-drag a rectangle on a place without magnetism.
4. When the four answers have a green tick: **Save Maps**.

Try it with made-up data whose answer is known: **File > Open Example Experiment**, folder
7 (:doc:`first_steps`).

What to measure
---------------

**Light at a small angle to the surface.** At 16°, as at many microscopes, the plane of the
surface shows with 96 % of the contrast, and what points out of it with 28 %. With light
from straight above every azimuth gives the same image, and there is no map: athina refuses
light at 80° or more above the surface.

**Which azimuths.** Three at least. Five, evenly round the circle (0°, 72°, 144°, 216°,
288°), are better:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Azimuths
     - What you get
   * - 2
     - No map. A domain that points out of the surface would look like one in the plane.
   * - 3
     - A map, but nothing can check it: three images always fit.
   * - 4
     - A mistake shows, but mostly not in which image it is.
   * - 5
     - athina can name the image that is wrong, and four are left without it.

How far apart they are counts more than how many there are. Five azimuths between 0° and
90° know the part out of the plane 7 times worse than five round the circle.

**For each azimuth both helicities**, all at the same photon energy, of the same place and
in focus. The map is made from these images, not from finished XMCD images: only their sum
shows the sample without its domains, by which athina lays them on each other.

**The first azimuth once more at the end.** It shows whether the domains have changed during
the hours of the series. It may stay in the stack as one more layer.

**In the field of view** you need

* some marks that are not magnetic: edges, dust, scratches. They tell how the images lie;
* if possible two or more places without magnetism, far from each other. There the XMCD must
  be zero (:ref:`magnetization-zero`);
* an object with a left and a right, or a domain whose direction you know. It is the only
  check of some things (:ref:`magnetization-unchecked`).

**A flat field** for each helicity: a slope or a spot in the light that stays with the camera
looks like a vortex once the images are turned back.

.. _magnetization-stacks:

From the raw files to two stacks
--------------------------------

This macro does it. Copy it into **Macros > My Macros…** (:doc:`macros`), then choose
**Macros > azimuth_series…**

.. code-block:: python

   def azimuth_series(plus_files, minus_files, azimuths="0, 72, 144, 216, 288", flat_plus=None, flat_minus=None):
       """Raw stacks of an azimuth series: two stacks for Magnetization Map, one layer for each azimuth.

       plus_files: a file for each azimuth, of one helicity.
       minus_files: those of the other helicity, in the same order.
       azimuths: in degrees, in the order of the files.
       flat_plus: the flat field of the first helicity, a dataset; it may stay empty.
       flat_minus: that of the other one.
       """
       def image(file, flat):
           stack = Load(file)
           return Average(Drift(stack if flat is None else Normalise(stack, flat)))
       angles = [float(one) for one in azimuths.split(",")]
       return {"plus": MakeStack([image(file, flat_plus) for file in plus_files], angles, "deg"),
               "minus": MakeStack([image(file, flat_minus) for file in minus_files], angles, "deg")}

For each file it divides by the flat field, corrects the drift between the frames and
averages them. Look at the order of the files in the window: it must be that of the
azimuths. ``MakeStack`` puts the azimuths on the z axis, where Magnetization Map finds them.
athina does not know what a macro did to the images, so the window then says **How the images
lie is not known: check the turn**. After this macro they lie as the camera took them, and
the FoVRot and the flip that it offers are right.

With averages that you have already, **Make Stack** does the same; type the azimuths in the
window then. Do not turn the images before: athina needs them as the camera took them.

The window
----------

Click the stack of one helicity, then ⌘-click the other one (Ctrl-click on Windows and
Linux), and choose **Magnetism > Magnetization Map…** athina asks which is **w1** and
which is **w2**: the one that you clicked first is w1. After **OK** the window starts by
itself. You can change every setting while it works, and
nothing is kept in the experiment before you save.

.. figure:: _static/manual/magnetization-map.png
   :alt: The window Magnetization Map with its table, the picture with arrow and rectangle, and the four answers.
   :width: 100%

   (1) The images, (2) the light, (3) how the image lies in the lab, (4) what is shown,
   (5) the light's arrow, (6) a place without magnetism, (7) the four answers,
   (8) what no image can check.

**The table** has a row for each image. ↑ and ↓ step through them.

``Image``
   Its tick says whether it is used. A right-click has more: exchange w1 and w2 in this
   image, or lay it by hand.

``Azimuth``
   How far the sample was turned, from the z axis. Double-click to type it. It may stay
   empty.

``Found``
   The azimuth that the images themselves say. **The map always takes this one**, so a
   mistyped azimuth does no harm.

``Apart``
   How far the image lies from where all the others ask for it, in pixels.

``Contrast``
   The XMCD of the image against the others. 1.00 is right. −1.00 means that w1 and w2 are
   exchanged in it.

**The settings**

``Light goes to``
   The direction in which the light travels, seen from above in the lab: 0° to the right,
   90° up. You need not calculate it: show the **Sum** and drag the orange arrow onto a
   shadow. It must point from the mark to the dark end of its shadow. It then lies along the
   shadows of every image. This number is the same for all your samples at one microscope,
   and athina remembers it.

``Above surface``
   The angle between the light and the surface.

``Bright: m points``
   Where w1 is brighter than w2, does the magnetization point along the light, or against
   it? That depends on the helicity of w1, and it is the other way round at the L₂ edge than
   at the L₃ edge. The choice turns every arrow round.

``FoVRot`` and ``Flip y-axis``
   As for XMLD maps (:doc:`how_to_xmld_map`): athina flips the images, does not turn the
   first one, and turns the color wheel and the arrows by −FoVRot instead. Without a FoVRot,
   directions count from image 1 as it lies, and the window says so.

``XMCD is zero``
   What is used as zero (:ref:`magnetization-zero`).

``Leave out``
   Pixels whose direction is known worse than this stay empty. Without a limit, places that
   are not magnetized in the plane would be full of colors that mean nothing.

**Show** has the sum of both helicities, the XMCD of each image, and the maps.

.. _magnetization-zero:

Where the XMCD is zero
~~~~~~~~~~~~~~~~~~~~~~

The two helicities are never quite equally bright. That adds a false XMCD, which would turn
the directions and look like magnetization out of the plane.

* **Shift-drag a rectangle on every place without magnetism**: bare ground, a pad. The
  XMCD becomes zero there in each image. With two rectangles or more, athina also takes off
  a slope that stays with the camera. Drag a rectangle to move it; ⌫ takes it away.
* **A film without bare ground**: draw none. When all domains lie in the plane, are equally
  strong, and point in three directions or more, that alone gives the zero. athina
  uses this only when the images agree with it. The fourth answer is then black: whether
  your domains are equally strong, only you know.
* **Neither**: the zero is not known, and the fourth answer is orange.

There is a map of the part out of the plane only with a rectangle.

The four answers
----------------

A green tick means that athina has checked it. Black means that nothing can check it here.
Orange means: look at it. Saving then asks once, and the history of the maps keeps the
doubt. Point at an answer to read all of it.

1. **Do the images lie on each other?** How far the worst image is off. Step through the images as well: your eye is the best
   check.

   * **image 4 lies nowhere**: it is left out. Is it of another place, or out of focus? If it
     is right, use **Lay by Hand…**
   * **cannot be told**: there are too few marks on the film. Look whether the sample stands
     still.
   * **the pattern repeats**: on an array of equal elements an image may lie one element
     beside its place. Look at the dirt and the marks: do they stand still, too?
   * **0.8 px apart**: walls between domains get a false part out of the plane. Lay the image
     by hand, or leave it out.
   * Black, **shadows can hide a shift**: the shadows turn with the light and can pull all images
     apart by the same amount. Only domain walls tell it, and here they do not, as with three
     images.

   **Lay by Hand…** opens the Warp window. Put the three cursors on three marks of image 1 and
   press **Reference**. Put them on the same marks of the other image and press **Apply
   Warping**. athina refines from there. If it cannot, it takes your three places as they
   are, and says so.

2. **Do the azimuths agree?** How far the typed azimuths are from those found.

   * **image 4: 217°, not 261°**: correct what you typed. The map is right either way.
   * **both ways round fit**: the pattern looks the same after the turn. athina then counts
     anticlockwise. Check it with a mark that has a left and a right.
   * **the other way than the last time**: is **Flip y-axis** right? On mirrored images every
     vortex turns the wrong way.
   * **0° to 90° only**: the map is right, but its errors are large.

3. **Does the fit describe them?** What the waves leave, compared with the noise.

   * **contrast −1.00, w1 and w2 exchanged?**: press **Exchange**. It counts for this
     calculation only; your datasets stay as they are. With four azimuths in steps of 90° two
     images can fit equally well. Then look up in your notes which one it was.
   * **contrast 0.80**: the polarization or the photon energy was another one, or the image is
     out of focus. Leave it out when you have enough others.
   * **7 × the noise** without a name: did the domains change in between?
   * **no check** (black): three images always fit.

4. **How well is the direction known?** The error of the usual pixel. That of every pixel is in the map
   ``angle_error``.

   * **zero not known**: draw a rectangle on a place without magnetism.
   * **a domain in the rectangle?**: move it, or make it smaller. Also a part of it on a
     domain is too much.
   * Black, **nothing checks one rectangle, two check each other**: draw a second one, far from
     the first.
   * **not known**: the third answer is orange, or hardly any pixel is magnetized in the
     plane.

.. _magnetization-unchecked:

What no program can check
-------------------------

With these mistakes the images fit as well as without them. The four answers stay green, and
the map looks fine:

* **the light's direction**. A wrong one turns all arrows by the same angle. Look at the
  shadows.
* **bright = along the light, or against it**. A wrong one turns all arrows round. You need
  one domain whose direction you know, for example after a field was applied.
* **FoVRot**. A wrong one turns the color wheel and the arrows against the image.
* **the mirror**. With a wrong **Flip y-axis** every vortex turns the wrong way. A letter or
  another mark with a left and a right must read correctly in the picture.
* **the angle above the surface**, for the size and the part out of the plane.
* **the helicities, with an azimuth every 90°**. When you measure them in turn (+ −, − +, + −,
  − +), w1 and w2 are exchanged in every second image. That gives a mirrored map. One more
  azimuth between two of them, such as 45°, shows the mistake.
* **rectangles on domains that point out of the surface**. The XMCD there is the same at every
  azimuth, as on bare ground. The part out of the plane is then wrong everywhere.
* **with one rectangle only**, a slope of the light that stays with the camera: it looks like
  a vortex.

The window writes in its last line what it took from you, and the history keeps it. The best
check is a sample with a known answer, once for each microscope: in a square with a closed
flux the arrows must run along the edges.

The map strictly shows the XMCD vector. It is the magnetization where the XMCD of your
material is proportional to it, as it is in Co and Fe.

What is saved
-------------

**Save Maps** makes a folder, for w1 = ``Co_plus`` the folder ``Co_plus_magnetization``:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Dataset
     - What it holds
   * - ``Co_plus_m_angle``
     - The direction in the lab, −180° to 180°, anticlockwise from the right. Empty where it is
       not known
   * - ``Co_plus_m_inplane``
     - The size in the plane, as XMCD: 0.05 is 5 %
   * - ``Co_plus_m_out``
     - The part out of the plane, plus is out of the surface. Only with a rectangle
   * - ``Co_plus_m_angle_error``
     - How well the direction is known, in degrees
   * - ``Co_plus_m_xmcd``
     - The XMCD images laid on each other. The z axis is the light's direction seen from the
       sample. Draw an area in a domain and press **Z** to see its wave
   * - ``Co_plus_m_sum``
     - The sums laid on each other, with the light's arrow on each

The angle map opens in colors that go once round the circle. **Magnetism > Arrow Map…** draws
its directions, longer where ``m_inplane`` is larger, and the drawing tools (**⌘T > Color
wheel…**) add the key to its colors. Both start turned by −FoVRot, and follow when you turn or
flip the map later (:doc:`how_to_xmcd_domains`).

The history of each map holds both stacks, the azimuths typed and found, how each image was
laid, the light, the rectangles, the four answers, and what nobody checked. **Select a saved
map and choose Magnetization Map… again**: the window opens with these settings.

Many series
-----------

**To Console** writes the command for the map you see. It calculates the same without the
window, also in a macro:

.. code-block:: python

   MagnetizationMap(Co_plus, Co_minus, light=0, grazing=16, zero=(100, 175, 25, 25))

It prints the four answers and stops when one is orange, unless you add ``anyway=True``
(:doc:`console_guide`).

See also: :doc:`basics/xmcd` · :doc:`how_to_xmld_map` · :doc:`macros`
