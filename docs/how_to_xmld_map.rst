.. _xmld-map:

XMLD maps: which way the domains lie
====================================

A stack of XMLD images, one for each angle of the light's linear
polarization, shows how the spin axis lies in every domain. **Analysis > Magnetism >
Fit XMLD Map…** (or the Magnetism panel's **Fit XMLD map**) fits every pixel
and saves the result as a map of angles.

**In short**

1. Select the stack in the Data Browser, then **Analysis > Magnetism > Fit XMLD Map…**
2. Give the light's angles as you set them, and check **FoVRot** and the
   flips. athina flips the stack, then fits it.
3. Read the map, ``<stack>_flipped_xmld_angle``, by a color wheel or arrows:
   its angles are directions in the lab, and athina starts both turned by
   −FoVRot, so that they fit the image (:ref:`xmld-unturned`).

To read the directions off the image itself, set **FoVRot turns the** to
**Image**: athina turns the stack to the lab before the fit. On
``<stack>_lab_xmld_angle`` 0° is to the right, positive angles turn
anticlockwise, and the color wheel and the arrows need no rotation.

.. figure:: _static/manual/xmld-lab.png
   :alt: A ring of six domains on the camera's image, turned to the lab, and as an angle map with color wheel and arrows.
   :width: 100%

   One sample, with the light at 0° (horizontal) in (1) and (2). (1) As the
   camera took it: the bright domains do not lie along the light. (2) Turned
   to the lab: they do. (3) The angle map, with its color wheel and arrows as
   they come.

The rest of this page says why this is right, and what to do in other cases.

The lab and the camera
----------------------

Everything follows from three facts:

* **The light's angle refers to the lab.** 0° is horizontal, and positive
  angles turn anticlockwise when you look at the sample from the light.
* **So do the angles of the stack**, one for each layer, and with them every
  angle the fit finds.
* **The camera does not show the lab.** It flips the vertical axis of every
  image, then turns the image by FoVRot, the rotation of the field of view.
  The value is in the metadata of each image.

A direction on the camera's image is therefore not the direction in the lab.
With FoVRot = 25°, for example:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Direction in the lab
     - The same on the camera's image
   * - 0° (horizontal)
     - 25°
   * - 10°
     - 15°
   * - 30°
     - −5°

While the direction in the lab turns one way, on the camera's image it turns
the other way. That is the mirror, and no turn alone can undo it.

**The way back** is to do what the camera did once more: flip the vertical
axis, then turn the image by FoVRot, counter-clockwise as you see it. A flip
and a turn done twice cancel out. The image then shows the sample as the light
sees it, and a direction on it is the direction in the lab.

That is what **Fit XMLD Map…** does with the whole stack before it fits when
**FoVRot turns the** is set to **Image**. It starts with **Color wheel and
arrows**: the stack is only flipped, and the turn is left to them
(:ref:`xmld-unturned`).
Turning an image moves its pixels, not the light, so the light's angles stay
as they are.

What the dialog asks
--------------------

.. figure:: _static/manual/xmld-fit.png
   :alt: The Fit XMLD Map dialog.
   :width: 70%

   (1) The light's angles, (2) FoVRot and the flips, (3) what FoVRot turns,
   (4) which angle the map shows, (5) the fit function it stands for; the line
   below it says what K2 is.

``FoVRot``
   Comes from the metadata when athina finds it there, also for a stack you
   made from single images and for an XMC(L)D result (made with athina 1.34 or
   later). Otherwise the dialog says so: type the FoVRot of the images. It
   starts with the last one you gave.

``Flip y-axis`` (on)
   Swaps top and bottom before the turn, as the camera does.

``Flip x-axis`` (off)
   Swaps left and right before the turn, for images mirrored that way.

``FoVRot turns the``
   ``Color wheel and arrows``, or the ``Image`` as described above
   (:ref:`xmld-unturned`). The map's angles are the same. athina starts with
   ``Color wheel and arrows``, and after that with your last choice. With
   FoVRot 0 there is nothing to turn, and the row is greyed out.

The turned stack is saved as ``<stack>_lab``, and its maps beside it. Your
stack stays as it is. Fitting it again with the same turn uses the same
``<stack>_lab``. A stack that is only flipped, its turn by FoVRot left to the
color wheel and the arrows, is saved as ``<stack>_flipped``; with FoVRot 0 a
flipped stack is in the lab, and is saved as ``<stack>_lab``.

**A stack turned before is not turned again.** A dataset's history holds every
flip and turn athina made of its images, also before you stacked them. If they
are in the lab already, the dialog starts with FoVRot 0 and no flips, and says
**Turned already**. Turning them once more would bring the camera's image back.
If they were rotated in another way (with **Rotate image…**, say), the dialog
starts with the turn that is left to the lab, and says so.

athina cannot know of a turn made in another program. Then set FoVRot to 0 and
untick **Flip y-axis** yourself: the stack is fitted as it is. Empty corners
are a sign of such a turn, and the dialog points to them. It also says when the
history does not tell how the images lie, as after a console command that can
turn them, or when images that lie differently were put into one stack.

.. _xmld-unturned:

Turning the wheel instead of the image
--------------------------------------

Every pixel is fitted on its own, so the fit finds the same angles however the
image lies. The turn only lets you read them as directions. With **FoVRot
turns the** > **Color wheel and arrows**, athina leaves the turn out: it flips
the stack, fits it, and turns the color wheel and the arrows on its maps
instead.

.. figure:: _static/manual/xmld-unturned.png
   :alt: The same angle map twice, turned to the lab with an upright color wheel, and not turned with a turned wheel.
   :width: 90%

   The same map with FoVRot = 25°. (1) The image is turned, and the wheel and
   arrows are as they come. (2) The image is only flipped, and the wheel and
   the arrows are turned by −25°. In both, a domain has the color that the
   wheel shows in the domain's own direction.

**Which way does the wheel turn?** Against FoVRot. Think of the map and its
wheel as one picture, as in (1). Turn the whole picture back by FoVRot, and you
have (2): the image is where it was, and the wheel has turned with it, by
−FoVRot. With FoVRot = −13°, **Colorwheel rotation** is +13°, and so is the
**Offset** of the arrows. athina fills in both when you add a wheel or arrows to
such a map, also after a filter on it or with weak pixels masked
(**Calculate…**, ``where(w2 > 0.1, w1, nan)`` with the amplitude as ``w2``, or
such a mask in the console), and on a stack made of such maps. After another line
of the console that may have moved or changed the angles, and on a stack made of
maps after such a line or of maps whose images lie differently, both start at 0
with a note: check a direction that you know.

**The flip stays.** Without it the image is a mirror image of the lab, where
the directions run the other way round. No rotation of the wheel can show that.

* **You gain** the pixels as the camera took them: no interpolation, no empty
  corners, no larger image.
* **You give up** reading directions off the image itself: the lab's horizontal
  is not horizontal on it. Use the wheel or the arrows. The angles also look a
  little noisier, because the turn averages neighbouring pixels.

If a wheel or arrows on such a map show other directions, athina says so: in
the wheel's dialog, and in the status of the arrow map, where **Set them** puts
the arrows right. (90° further, the angle of the other end of the signal, is
fine too.)

To have such a map in the lab later, fit ``<stack>_flipped`` again with
**Image**. Or turn the map with **Image > Geometry > Rotate Image…**, by FoVRot: its wheel
and its arrows turn along. (Turn the amplitude map as well when the arrows take
their weight from it: the two must have the same pixels. If they lie turned
against each other, the status of the arrow map says so.)

What the fit finds
------------------

As the light's angle x turns, the signal of a pixel rises and falls, once
every 180°. The fit draws this wave through the measured points:

.. math::

   I(x) = K_0 + K_1 \cos\bigl(2\,(x - K_2)\bigr)

.. figure:: _static/manual/xmld-signal.png
   :alt: The signal of one pixel against the light's angle, with the fitted wave.
   :width: 70%

   One pixel, in the window of **Inspect XMLD Fit**: (1) the signal is largest
   with the light at 30°, (2) and smallest 90° away, at −60°; (3) the fit's
   parameters.

* **K0** is the mean signal.
* **K1** is how far the signal swings around it, never negative (unless you type
  the constraint ``K1 <= 0``).
* **K2** is the light's angle where the signal is **largest**. This is the
  value of the map.

So the map shows, for each pixel, **the light's angle at which it is
brightest**. You can check that without any fit: step through the layers of
``<stack>_lab`` (or ``<stack>_flipped``) and find the one where a domain is
brightest. Its light angle is the map's value in that domain, to within half a
step.

(The wave is often written with a squared cosine. It is the same one:
cos²(x − K2) = ½ + ½ cos(2(x − K2)).)

Where the spin axis is
----------------------

The XMLD signal depends on the angle between the light's polarization and the
spin axis. The spin axis therefore lies along the angle of the largest signal,
or along that of the smallest, 90° from it.

**The data cannot tell which of the two.** Both describe the same wave, and
the fit is equally good. It depends on the material, on the photon energies,
and on how the dichroism was calculated: swapping w1 and w2 in
(w1 − w2)/(w1 + w2) turns the largest signal into the smallest.

You choose in the dialog, with **Map the angle of the**:

.. list-table::
   :header-rows: 1
   :widths: 26 40 34

   * - Choice
     - Fit function
     - Map, for the pixel above
   * - Largest signal (default)
     - ``K0 + K1*cos(2*(x - K2))``
     - 30°
   * - Smallest signal
     - ``K0 - K1*cos(2*(x - K2))``
     - −60°

* **If you do not know, keep the largest.** The domains, their walls and the
  angles between them are the same with either choice. Only the whole map is
  turned by 90°.
* **If your signal is smallest with the light along the spin axis,** choose
  **Smallest signal**, and the map shows the spin axis itself.
* **To find out,** look at a place where you know the spin axis. If the arrows
  run across it instead of along it, take the other choice.

.. note::

   In a crystal, the signal can also depend on how the polarization lies to
   the crystal's axes. The largest signal is then not exactly along the spin
   axis, or across it. Check the map on a sample whose axis you know before
   you rely on single degrees.

The rest of the dialog
----------------------

``First angle`` and ``Angle step``
   The light's angles, as they were set. They start from the stack's z axis
   when it is in degrees or radians. For uneven steps tick ``List each angle``
   and give one angle for each layer. ``Fit angles`` shows the angles the fit uses.

``Reference region`` (off)
   Divides each layer by its mean in a rectangle with light but without magnetic
   signal, for light that changed from image to image
   (:ref:`xmld-reference-region`).

``Also save`` > ``Significance of the wave (%)`` (on)
   One more map, for leaving out the pixels that show only noise
   (:ref:`below <xmld-maps>`).

``Fit function`` and ``Constraints``
   The choice above writes the function. You can type your own function of x,
   with the parameters K0, K1, K2…; x and K2 are in radians there, while the
   map is in degrees. The line below says what K2 is in your function. If it
   is not the light's angle, or athina cannot tell, the map is called
   ``_xmld_phase``: do not take its values for directions unchecked. A color
   wheel and arrows on it start at 0, also on an image that was not turned; the
   dialog says where 0° of the lab is on it then. Any
   function that is one wave in 2x is solved exactly; other functions are
   fitted step by step, which takes much longer.

.. _xmld-maps:

The maps
--------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Map
     - What it shows
   * - ``_xmld_angle``
     - K2 in degrees, above −90° up to 90°. θ and θ + 180° are the same
       polarization, so −89° and 89° are only 2° apart.
   * - ``_xmld_amplitude``
     - K1, how strongly the signal depends on the light's angle, in the unit of
       the stack's values (none after a division by the reference region).
   * - ``_xmld_offset``
     - K0, the mean signal, in the same unit.
   * - ``_xmld_chisq``
     - The sum of the squared differences between the points and the wave.
   * - ``_xmld_success``
     - 1 where the fit worked, 0 where it failed.
   * - ``_xmld_significance``
     - How surely the pixel has a wave, in %. 99 means that noise alone makes
       so strong a wave in 1 of 100 pixels.

**Pixels with nothing to fit are left out**, such as the empty corners the turn
leaves. A pixel needs values at three different light angles within 180°, and
they must not all be the same, as in a region filled with zeros: any angle would
fit that. Pixels left out stay empty in all maps, and the message at the
end says how many there were. (A drift correction repeats the outermost pixels
along the edges. Those are fitted like the others: do not read domains there.)

**Weak pixels do get an angle, but it means little.** Where the signal hardly
changes with the light's angle, the fit follows the noise. Look at
``_xmld_amplitude`` before you trust a domain. The arrow map weights its arrows
by it, and the angle histogram can leave weak pixels out (**Only where**).

* **The amplitude is never negative, so noise alone gives one**: about
  1.25 × noise × √(2 / number of angles) with angles over the whole 180°, and more with
  angles over a part of it. A mean amplitude of that size is no XMLD. When
  half of the pixels show no more than that, the status bar says so.
* **The significance leaves out what noise makes.** In the angle histogram take
  ``XMLD significance`` under **Only where**: it starts at 99 %. In an empty area the
  values are spread evenly from 0 to 100, so 1 of 100 empty pixels stays, on the bright and
  on the dark side of the image alike. The amplitude tells better how strong the signal is; the
  significance cannot make weak data better. It needs four angles, and few tell little about the
  noise: half of the pixels reach 99 % with a wave of 1.5 times the noise at 12 angles, of 4 times
  at 6, and of 50 times at 4. It cannot tell XMLD from light that changed
  (:ref:`xmld-reference-region`).
* **Take the light's angles evenly over 180°.** With angles from 0° to 90° only, noise
  prefers two directions, 45° and −45°, and the histogram shows two axes that are not in the
  sample. The dialog says when the angles leave out so much.
* **Bin the stack before the fit**, not the map after it (**Binning**): the angles of weak
  pixels cannot be averaged back to the right one.

**Inspect XMLD Fit** shows the points and the wave of one pixel at a time: the
quickest way to see whether an angle is real. It gives the errors of the parameters, from
how far the points lie from the wave. An angle whose K1 is less than three times its error
is called uncertain.

Two buttons draw the errors, one at a time; press a button again to hide them:

* **Error bars**: how far the points scatter about the wave, as one standard deviation:
  the root of χ² over the number of points minus that of the parameters. It is one number for the
  pixel, so all bars are equally long. They are not errors measured for each angle.
* **Error band**: how well the wave is known, as one standard error at each angle, from
  the errors of all parameters together.

With as many parameters as points, or points that lie on the curve, there are no errors.
The line above the graph says so.

.. _xmld-reference-region:

Light that changes from image to image
--------------------------------------

**Light that changes from image to image looks like XMLD.** When the ring current falls
during the series, or the flux differs a little between the images, all pixels rise and
fall together, and the fit finds one direction for the whole image. A decay of 5 % over 12
angles makes an amplitude of 1.8 %. The status bar says when all pixels share such a wave,
and the History keeps it: it can also be the sample, when one kind of domain prevails.
Remove it: fit (w1 − w2)/(w1 + w2), where a change that both images of a pair
share cancels, or divide each layer by the mean of a
region without magnetic signal (below), or by I0 (**Normalise by line**). Do not divide by the mean of
the whole image. That takes away the sample's own mean XMLD as well.

**The reference region.** Draw a rectangle (**ROI Draw**) where there is light but no magnetic
signal, open **Fit XMLD Map…** and tick **Reference region**: the rectangle is filled in, as x, y,
width and height in pixels of your stack; you can also type it. athina divides each layer by its
mean there before the fit; a layer without any value is left out. The offset and the amplitude are then shares of the light in the region:
an amplitude of 0.018 is 1.8 %. A limit in **Constraints** such as ``K1 >= 5`` must be one too. The
status bar says by how much the light changed.

* **Never take a region inside a domain.** Its XMLD would be put, with the opposite sign, on the
  whole image. athina cannot see this.
* **Take a large region.** Its own noise goes to every pixel: at 5000 counts, 10 × 10 pixels
  can make a false amplitude of 0.1 %, 60 × 60 pixels one of 0.02 %.
* **Subtract the camera's dark level first**, or a part of the change stays wherever the image is
  brighter or darker than the region.
* It is for intensities. In (w1 − w2)/(w1 + w2) the mean of a region without signal is about 0:
  nothing to divide by.

The tick is off again at the next fit. The History keeps the region (``reference_region_pixel``, in
pixels of your stack, also when the maps are flipped or turned) and the light in it
(``reference_light``), ``<stack>_lab`` and ``<stack>_flipped`` are saved
undivided, and **Inspect XMLD Fit** shows the points as they were fitted.

Color wheel, arrows and histogram
---------------------------------

On a map in the lab every angle lies along itself, and nothing has to be
turned: leave **Colorwheel rotation** at 0 (:ref:`drawing`), and the arrow
map's **Offset** at 0 with **Anticlockwise** ticked (:ref:`arrow-map`). They
start like this. The angle histogram shows the same directions
(:ref:`angle-histogram`). On a map that was not turned, the wheel and the arrows
start at −FoVRot (:ref:`xmld-unturned`). The angle histogram shows the lab's
angles there too, not the directions on the image.

**Rotate by FoVRot** is not for the XMLD maps: it flips the image as well, and
would turn it under its angles. athina asks before it does that. Draw the arrows
on ``<stack>_lab`` (or ``<stack>_flipped``) or on one of the maps: on your own
stack, which is the camera's image, they would lie at other places.

Maps from athina 1.33 and earlier
---------------------------------

Until version 1.33 the fit was ``K0 + K1*sin(2*(x + K2))`` on the camera's
image, and its map was called ``<stack>_xmld_phase``. The wave is the same, but
this K2 is another number: the signal is largest at 45° − K2, not at K2.

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - The pixel is brightest with the light at
     - ``_xmld_angle`` (now)
     - ``_xmld_phase`` (before)
   * - 0°
     - 0°
     - 45°
   * - 20°
     - 20°
     - 25°
   * - 45°
     - 45°
     - 0°
   * - 70°
     - 70°
     - −25°

A phase map still tells the domains apart, but **its values are not
directions**, and neither are the colors of its color wheel or its arrows. Fit
the stack again to get them.

That version could also add a **FoV rotation** to the light's angles. That did
not bring the map into the image's frame, because the camera's image is
mirrored. FoVRot turns the stack now, not the angles.
