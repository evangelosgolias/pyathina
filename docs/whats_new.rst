.. _whats-new:

What's new
==========

What changed in each release, newest first. **Help > What's New in athina**
opens this page. Every change is listed in the `history of the repository
<https://github.com/evangelosgolias/pyathina/commits/main>`_.

1.83.0 — 2 January 2027
-----------------------

Curves of a graph can be moved, multiplied, put on a right axis and drawn with error bars, and each text has its own font, size and color.

Check these graphs if you have used them
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Derivative** and **Fourier Transform (FFT)** are for the curve of **Compare**, too. It was drawn as its data beside them.
* **Particle Analysis**: with a log axis the bars of the histogram stayed as they were beside the numbers of the log axis. It has no log axes any
  more.

New in the graphs
~~~~~~~~~~~~~~~~~

* New: the window **Curves** in place of **Profile Style** (double-click a curve, **Style**, or right-click > **Curves…**). It lists all
  curves of a graph, changes several at once, and has markers alone, sticks, bars, opacity, **Fill to zero**, offset and multiplier
  (:ref:`curves-window`).
* New: **hold the mouse on a curve** and it goes with the mouse; with Option (Alt) it gets higher or lower. The data stay as they are, and so
  do the numbers of cursors on the curve, fits and exports. A line under the graph says that a curve is moved (:ref:`move-a-curve`).
* New: a **right axis**: right-click a curve > **Move to Right Axis** (:ref:`right-axis`).
* The window **Axis** has **Cancel** and **Apply** in place of Close: the graph follows at once, **Cancel** takes back what you did, **Apply**
  keeps it. **Autoscale** sets the range to the lowest and highest number of the curves on the axis (:ref:`axis-dialog`).
* New: **Error bars** and **Error band** in the windows that show the fit of one pixel, **Inspect XMLD Fit** and **Inspect Moment Maps** (XMCD):
  how far the points scatter about the fit, or how well the fitted curve is known (:doc:`how_to_xmld_map`, :ref:`inspect-moment-maps`).
* New: **error bars** in % of the value, as its square root, constant or from datasets, also as a shading (:ref:`error-bars`).
* The **right-click menus** of graphs and images are short and depend on what is under the mouse. pyqtgraph's entries are gone: log axes, grid and
  reverse are in the menu of an axis and in the window Axis, derivative and Fourier transform under **Show as** (:ref:`show-as`). No longer there
  are Visible Data Only, Auto Pan Only and the strength of the grid, and on the images of some tools a typed range and the grid.
* The histogram of **Particle Analysis** and the cross sections of the periodic table have the window **Axis**, too.
* **Fill to zero** on a log axis goes down to the edge of the graph. It ended at 1.
* The legend shows a curve with a fill as a line with a patch of the fill below it.
* **Log** on the x axis is for both graphs that share it. With the residual of a fit only one of the two changed.
* On the Mac the Data Browser came to the front after a color was chosen. The graph stays there now.
* New: **Right-click > Text…** on a graph or an image (also **Graph > Text…**) sets the words, font, size, color, bold, italic, underline
  and strikethrough of each text: the title, the titles and numbers of the axes, and every name in the legend, one by one or all
  together (:ref:`text-window`).
* New: codes for some letters only, in everything you type: ``\b{…}`` bold, ``\i{…}`` italic, ``\u{…}`` underline, ``\s{…}`` strikethrough,
  ``\red{…}`` a color, ``\16{…}`` a size, ``\Arial{…}`` a font, ``\red,b,16{…}`` together (:ref:`typed-codes`).
* **Text size** moved from the dialog Axis to **Right-click > Text…**. Sizes you set before, also as a default, stay.
* Text from the drawing tools (⌘T) can have another font, and be italic, underlined and struck through.
* Figure pages take the colors and styles of the texts from the window; font and size stay those of the journal.
* The number of a new **scale bar** has no black box behind it. A thin dark edge, as the bar has, keeps it readable on light images. For a
  box, click the bar with the drawing tools (⌘T) and tick **Fill**.

1.82.0 — 2 January 2027
-----------------------

Windows and graphs were improved in many places, from a list of wishes: see "New in the windows and graphs" below. There are also
corrections from a long search for wrong numbers through every part of the program: about 170 faults, most of them in cases that are rare,
such as uneven axes, missing values and energies measured twice.

Check these results if you have used them
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These could give a wrong number without a word.

*Angles to k, derivatives and smoothing*

* **Convert Angles to k…** with a second axis (tilt, deflector or photon energy): when no angle was measured exactly at normal emission,
  the second k axis ended a little too early and the values there were missing, in the worst case the whole column at k = 0. Convert such
  maps again.
* **Convert Angles to k…** with a deflector: where the two angles together reach 90° or more from normal emission there is no k. Numbers
  that a file holds there entered the points beside. The dialog and the history now say how large that part is, and a map that lies there
  completely is refused.
* **Convert Angles to k…** read an energy axis in MeV as meV.
* **Convert Angles to k…** of a single angle at normal emission gave the same column twice, and **Points along k** of 1 gave 2.
* **Laplacian** and **Curvature (2D)** along an axis with steps of very different size, or with an energy read twice or nearly: the whole
  axis was counted in pixels, and a straight slope had false lines where the steps change. The axis keeps its steps now. Points too close
  together are averaged as one place, and the message and the history say so. Calculate such maps again.
* **Curvature**: a hot pixel in the first or last row or column, or on an uneven axis, could set C₀ without a word. It is told now.
* **Differentiate** gave a slope from nowhere where X turns back or stays the same. It gives no value there now, and a note.
* **Smooth…**, **Savitzky-Golay**, with a wide window and a high order (101 points, order 10) gave nearly zero in the middle of a
  spectrum.

*Profiles and the Slice viewer*

* A slanted line wider than one pixel on an axis with uneven steps averaged along a wrong direction. In the Slice viewer, points added on
  a straight path changed the signal.
* On uneven axes of different units the distance along a slanted line was too short where the steps change, and so were the places of the
  points after it on a path.
* **Slice Viewer**: a line on one of two layers with the same energy could read the other layer. A saved mean of some slices of an
  unwrapped phase could be another value than the window showed. After a new scale of the layers, the saved lines, planes and areas
  pointed to other energies.
* A wide line over complex pixels without a value could join the real part of one pixel with the imaginary part of another.
* **Z profile** of an area of a complex image in single precision could lose a weak signal, or change when the image was turned.
* A line profile of a map of angles could be another one after **Reverse**, where a sample lay halfway between two pixels.
* A distance calibrated with **Set scale…** got another value when two changes of the image's scale brought its factor to 1 in between.
* The mark of a saved polygon, ellipse or slanted line stood over other pixels after uneven steps were made even. It goes off the image
  now, athina says so, and **Restore from backup** brings it back if it was measured before that step. The sum rules no longer take such
  an area.
* **Measure** on images: with the cursors moved on after **Set scale**, a change of the image's scale gave the scale another number: 10
  pixels set to 5 could read 10. The scale keeps its number at the place where it was set. Where the new units of x and y allow no
  distance there, it is removed and athina says so.
* **Slice Viewer**: a line drawn after a path was turned (Option-drag) lay turned as well, not where the mouse went. After a change of the
  scale, a point already clicked for a path could stay at its old numbers.

*Drift, layers and the console*

* **Apply saved drift correction**, and ``ApplyDrift`` in the console, could move a partner one pixel more or less than the stack it
  follows, where each pixel takes the nearest one (**Nearest** in Preferences, maps of angles or numbers). The whole pixels really moved
  are now saved beside the shifts measured.
* Two drift corrections to the nearest pixel, one after the other, were saved for **Apply saved drift correction** with up to half a pixel
  too much.
* A drift correction of a map of domains onto another image, in the console, made pixels of a class that the map does not have.
* Shifting by whole pixels changed counts above 2^53, and with cubic interpolation a gap grew over the pixels beside it. Whole pixels are
  copied now.
* Resampling (linear): a bright pixel beside a missing one could add to a weak value next to it.
* ``Concatenate`` of 4D waves along their layers gave the layers of the second wave wrong photon energies: they went on with the steps of
  the first wave.
* ``Redimension/E=1`` left photon energies and exposures on layers that hold pixels of other images. They are taken off now, and a note
  says so. ``InsertPoints`` of 0 layers took them away from all layers.
* ``Sort`` and ``MakeIndex`` with very large whole numbers as the key, such as times in ns, left the waves unsorted.
* ``SplitWave`` with the same name twice in ``/NAME`` replaced the first new wave by a later one. It is refused now.
* Python console: pixels of a complex image set to NaN had the imaginary part 0, which lowered its mean. They have no value now.
* ``Formula`` of 4D data took the unit from the first part of the data alone: with a dark first image a ratio of angles was taken for an
  angle.

*XMC(L)D, Calculate and normalisation*

* **Interactive XMC(L)D**: a w2 that was both moved and warped is sampled once from the original. The edge that the drift had repeated
  came back into the image and gave a false signal and factor.
* **Interactive XMC(L)D**: **Stats** and the saved history counted the repeated border again after **Rotate Axes**, and **Stats** stayed
  as it was after a filter. **Stats** gives the XMC(L)D of the means also where w2 averages to zero.
* **Zero in ROI**: the error given is that of the whole region (it could be three times too small with empty pixels in a region wider than
  512), and a region with one pixel gives no factor.
* **Interactive Calculation**: **Save** after a corrected formula kept the image from before the shift, and the history could give the
  second formula the numbers of the one before.
* **Calculate**: a masked pixel of a complex image had the imaginary part 0, and a value divided by zero had a phase such as 45°. Both
  have no value now.
* **Calculate**: the ratio of two images with a unit has none any more where its numbers are those of w1; it was averaged as an angle.
  ``w2`` alone has the unit of w2.
* **Split Stack**, **Random Sample**: a pixel whose averages are zero could show an XMC(L)D of 1 or −1, by the order of the layers. The
  macro of **Split Stack** gave a result for a file with an empty layer, from the other layers; it gives none now, as the command.

*Phases, FFT and 4D data*

* **Unwrap phase** of an image cut into parts by a dead line (0 or no value): the parts could lie whole turns apart. They are brought
  together over the gap.
* Unwrapped phase of layers: an empty or dark border made jumps of 360° between the layers. Pixels of exactly 0 take no part now, and dark
  ones count little.
* **Extract to dataset** and the **t–z map** of an unwrapped phase: a missing image in a 4D dataset put others on another turn, and a step
  of 100° became −260°.
* **Remove phase ramp** on an axis with uneven steps: a large step outside the ROI, or in a part without values, left a ramp in the ROI.
  Where the steps from pixel to pixel cancel, it put a slope of no meaning into the image; it changes nothing there now and says so.
* **Sum chunks** of maps of angles kept the unit, and a later average took the sums for directions. The sum is plain numbers now, without
  a unit.
* **Average chunks**, **Sum chunks** and region profiles of complex data: pixels without a value had an imaginary part of 0, which lowered
  the mean.
* **Combine as complex** took two datasets far from the origin for the same pixels although one ran the other way or lay a pixel beside.
* **FFT** of a stack: a layer without values became zeros and lowered an average of the transforms. It stays empty now, and the status bar
  names it.
* **FFT** of complex values in degrees or radians: an average of the magnitudes was taken as one of directions.
* **FFT** and **FFT filtering** along an axis that does not change (images taken one after the other at one energy) gave frequencies per
  eV. They are per pixel now.
* **FFT filtering** of a phase that does not wrap gave a wrong background when the phase in another layer did. A mask has to be drawn
  again when the unit of an axis changed; it removed another frequency.
* A phase image with an infinite pixel: averages, FFT filtering and line profiles took amounts for directions, or directions for amounts.
* **Combine into 4D** gave a stack recorded at 1500 eV the photon energy of another recorded at 1500 keV, and forgot it when the two were
  the same energy in keV and eV.

*Magnetic maps and particles*

* **Particle analysis**: touching particles are separated as in ImageJ, only at a neck. A rod stays whole at any angle (it came apart into
  2 to 15 pieces). Discs that overlap by half count as one now, and noise gives fewer particles. Counts change: analyse again where you
  compare them.
* **Particle analysis**: the perimeter no longer depends on which side of a nearly square pixel is the longer one, and a single pixel on
  an uneven axis has the eccentricity 0.
* **Arrow Map** read angles in milliradians as degrees or radians: the arrows and the saved angles were wrong.
* **Arrow Map** took the amplitude map of another XMLD fit, or a map of particle numbers, as the weight by itself. Without an own map it
  takes none now, and the status says why.
* **Angle histogram**: after **Save current view** or **Bin** of an XMLD fit's maps, **Only where** counted all pixels without a word. It
  takes the significance that belongs to the new map now. A map whose fit has none was counted by that of another fit; the window says
  what is missing.
* **Angle histogram**: a series asked for just after a change of degrees or radians used the unit from before, and one infinite pixel in
  the map for **Only where** rounded a small limit to 0.
* **Magnetization map**: beside a strip that is missing in one image the error of the angle was far too small. The checks also see stripes
  that are one pixel wide now.
* **RGB composite**: the class map and the masks use the computed threshold itself, not the rounded number in the box, also for values
  above 1e15.
* **Domain polar plot**: the unit of the angles was read from the first layer only, and the size map was chosen by itself also where it
  does not lie on the directions.
* **Inspect XMLD Fit** and **Inspect Moment Maps** went on with the fit of another place when a console command had moved the pixels of
  their image. They close then.

*XPS*

* **XPS profile**: when its image was turned, flipped or shifted, or had its axes exchanged, while the window was open, Low KE, High KE
  and the line stayed at their x and y, and the energies were wrong without a word. The window now says that you must set them again.
  Where the steps of x and y differ it can also ask for the energy per pixel, which is another number along the other axis.
* **XPS profile** of an image binned along x or y alone, with an energy per pixel recorded and the energies not exactly along x or y:
  after another scale of the image (**Change Scaling…**, ``SetScale``) the energies were up to about 2 eV off. **Restore from backup**,
  and **Undo** of a line that bins and scales, could also give a wrong energy scale.
* **XPS profile**: one in binding energy could go over to kinetic energy when its image got another scale. It keeps binding energies.
* **XPS profile**: a photon energy or start voltage that a file keeps as a plain list stays with its layer when a stack is reversed,
  resampled or reduced. It was that of another layer.
* **XPS profile**: a layer without a recorded energy per pixel or work function had that of the layer shown before. It takes the one of
  the other layers when these all have the same, and has no spectrum when they differ, until you type it. The text below the graph says
  which numbers are not recorded.
* **XPS profile**: a value you typed stays for every layer, also after a layer that has the same value recorded.
* **XPS profile** along an oblique line of an image binned or resampled differently along x and y has the right energies, also when an
  older athina binned it.
* **XPS profile**: a photon energy, energy per pixel or work function of 0 counts as not recorded. An average over images of which some
  record no photon energy has none; it was that of the first image. One energy per pixel or work function that all others share is kept.
  In **Compare**, a recorded start voltage of 0 V is used.
* **XPS profile**: a z axis of photon energies or start voltages without a unit is taken as keV where the recorded ones say so.
* **Stitch Layers…**: each layer is used with its own recorded energy per pixel and work function; it was that of the layer shown. A layer
  without energies, or without a photon energy, is named.
* **Stitch Spectra…**: binding and kinetic energies are told apart also when the name of the axis gives the photon energy. Which points
  are left out at the ends, and the noise at steps of 0.05 eV, no longer depend on rounding.
* **Stitch Spectra…**: overlaps too short to match by are compared too, and the sentence gives the largest difference of all overlaps.
  With few points or many overlaps good windows were called orange too often. It says when a part was measured in finer steps than the
  result can have.
* **Rotate image** and **Rotate Axes**: a recorded energy per pixel of an image whose pixels are not square turns with the image; XPS
  energies were stretched or shrunk. At other angles than quarter turns it is not kept for such images, and athina says so.
* **Combine into 4D**: the recorded values of a scan in the opposite direction are turned with its images.
* **Average** with **Power Spectrum (FFT)** draws the mean of the spectra shown, not the spectrum of the mean curve.
* Saved XPS settings: a width of more than 200 pixels is kept on an image with smaller pixels.
* **Bin** in the console on an image with a falling y and rows that fill no bin, and values interpolated at finer steps: the marks of its
  saved profiles keep their place.

*Sum rules*

* **XMCD Sum Rules…**: with energies measured three times or more, also when they differ only by rounding, the order of the readings could
  give a moment that is not there. Each energy counts once now, with the mean of its readings.
* **XMCD Sum Rules…**: the automatic L₃ | L₂ split lay on the second white line when that is the stronger one, when the lines are dips
  (transmitted intensities), or when the first line has a second peak or the background is curved, and p, and with it the spin moment,
  came out wrong. For Ni on a rising background the satellite 6 eV above the line now counts to L₃; it could count to L₂ before.
* **XMCD Sum Rules…** and **Moment maps**: one infinite pixel (a division by an I₀ of 0) took a whole bin, or that energy of a whole
  region, out of the result or changed it. It counts as a pixel without a value now.
* **XMCD Sum Rules…** in keV or meV: the mean at the pre- and post-edge points could miss a reading, and the check with the post-edge
  point moved by 2 eV could show no change, where the same data in eV were right.
* **XMCD Sum Rules…**: the ± was too large when w2 repeats energies in other steps than w1, or goes on far beyond w1.
* **Moment maps** with binning: the ± was up to 30 % too small where some camera pixels are missing at the peaks. A pixel missing in an
  image of w2 that no energy of w1 uses left that pixel of the maps empty.

*Peak fitting and energies*

* **Peak fitting…** with a **Shirley** background: a gap in the spectrum on a line made Shirley k up to seven times too large. Fits saved
  before over such a gap keep their old k until they are fitted again.
* **Peak fitting…** and **Background…**: with energies measured more than once, **Shirley (data)** and **Tougaard (data)** changed with
  the order of the readings, and the areas with them. Each energy counts once now, with the mean of its readings.
* **Peak fitting…** on a very large offset stopped far from the peak, and a fit of a doublet's second line alone in a narrow range ended
  with an area of 0.
* **Peak fitting…** with only the second line of a doublet in the range: position and ΔE had small errors although only their sum is
  known. They show ± — now.
* **Peak fitting…**: changing the axis between kinetic and binding energy with **Doublet** off left the second line on the wrong side when
  it was switched on again.
* **Peak fitting…**, normalization by points: the error of the edge step was two to three times too small for a scan with four or nine
  readings at each energy, and too large for points between two energies.
* **Peak fitting…**, **Fit all**: a spectrum that ends before the post-edge point was normalized by its last value, which can lie on a
  white line. When it ends more than one step before the point, it is listed as not fitted now, with the reason.
* **Fit maps**: the area of a line that takes its width from another could be twice too large in pixels whose energies do not determine
  that width, and a line too weak to have a position got that of the start. Both stay empty now and are counted.
* **Fit maps**: for a spectrum whose energy axis has no unit, positions from a stack in keV were saved as keV. They are in eV, as the fit.
  The map of the residual is empty, not 0, where a pixel has only as many energies as free values.
* **Quantify…** with only the second line of a doublet in the fit range: its area was too large when the component's name had no level
  ("Fe 2p", "Peak 1"). For such a doublet **Calibrate…** offered gold as the reference; it offers Fe 2p3/2 now.

*Files and scans*

* SoftiMAX ptychography: points without a position, without a whole frame or without a valid pixel counted as zero or at the wrong place,
  and with all detector files missing the map was zero. They are left out and told now. Scans whose files name nm, keV or ms were read as
  µm, eV and s.
* A scan that was stopped and is read through a virtual HDF5 dataset has only the images that were written. The empty ones counted as
  zeros and lowered the average. Values never written to an HDF5 file are no longer read as 0, such as a photon energy of 0 eV.
* NeXus: an offset or a scaling factor without a value in the file made all values or energies zero or shifted them. The values stay
  unscaled now, the axis is numbered, and the status bar says so.
* NeXus: the energy of a pump beam in a group of its own was taken for the photon energy, and errors with fewer points than their signal
  shifted its energies by up to half a step. Images keep the unit of their values now, so averages of angles in them are right.
* Files of a scan up and of one down were joined when their axis has very small numbers, such as delays in seconds.
* STXM headers with an empty place in a list of points are refused now; their energies were shifted by one layer.
* **STXM** reference fit: where a reference has no value, that energy is left out and the window says so. A straight line over the gap
  gave wrong amounts. A map of a fit over all energies brings **All** back, not the energies its references covered.
* **Scan List**: 700.10 eV stays 700.1 eV when 700.9 eV is there, too; the layers could come in the wrong order. A scan whose files were
  all replaced since the last look was imported with the note on the old one.
* A damaged PNG file was loaded with its missing rows as zeros. It is refused now.

*Robust and spectral PCA*

* **Robust PCA** stopped too early and put up to half of a moving signal into the background. It takes longer now, up to about eight
  times. Calculate such results again.
* **Robust PCA**: empty pixels count as not measured (an empty border put part of a flat layer into the foreground), and very small and
  very large numbers give the same result as others.
* **Spectral PCA**: spectra with a mean of zero are left out whatever the order of the layers; one of them could become the whole first
  component. Clusters are right, too, where the spectra lie on a high background.

New in the windows and graphs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*Data*

* **Change Scaling…** sets start, step, end, units and labels of several datasets at once, and the unit of their values
  (:ref:`change-scaling`). It shows the SetScale command that does the same. Pick the datasets in its list, or right-click them in the
  Data Browser or on a graph.
* **Display** in the Data Browser shows every dataset that is selected: each image in its window, 1D datasets together in one graph.
  Before, only one of them came.
* **Export Profiles…** (**File > Export**) takes the place of Profile as TXT: one or several 1D datasets, or the curves of a graph, as TXT
  or CSV, with one x column for all, x and y for each, or a file for each (:ref:`export-profiles`). athina loads these files back with
  their names and units.

*Graphs*

* **Graph > Save Graph…** also keeps the graph of saved profiles, with all its curves, legend, axes, zoom and drawing. **Graph > Saved
  Graphs** opens it again, and a figure can take it.
* The **Axis dialog** (:ref:`axis-dialog`) has **Reverse**: an axis runs the other way, in graphs, images, the Slice viewer and figures.
  Only the drawing turns; the data and what you measure stay. **Labels** shows numbers and title, the title only, or none. **All** in the
  list **Axis** sets ticks, labels, decimals and text size of all axes at once. In the console, ``ModifyGraph noLabel`` does as in Igor.
* The **title above a graph**: double-click it to type another, or empty it to take it away. Right-click > **Title** brings it back.
* **Drag a name in the legend** up or down to change the order of the curves there.
* Saved profiles get their colors for each image anew: the first one of any image is red, and a removed one frees its color. A curve added
  to a graph takes a color that the graph does not have yet.
* Right-click > **Clear drawings** on an image or graph removes what is drawn without the drawing tools.

*Cursors, lines and measuring*

* Images and graphs of curves have **four cursors**, A to D (⌘I): drag the letters from the strip below, or type x and y. Each pair, A–B
  and C–D, gives Δx and Δy, on images the distance too. On a graph a cursor sits on a curve, or is **Free** and reads the axes where it
  stands, as in Igor. ⇧-drag moves both of a pair. Right-click a cursor for cross or crosshair, size, color, and to hide its letter
  (:ref:`cursor-a`).
* Measuring on images is in one panel, **Image measurements** (key I): distance and angle, the places of the cursors, which can be typed,
  the scale and the marks. The Operations Panel has one button for it, **Measure distances**.
* A scale is real or **reciprocal**: for a diffraction pattern, type what the distance between the cursors stands for, and twice as far
  reads half as much. **Show scale** draws where the scale was set.
* The **ends of a line** and the **middle of the area** of a Z profile can be typed above the graph of the profile, in the units of the
  image.
* Lines and the middles of areas **stay on their image**. A line that ended outside had points without a value. Where athina cuts a line,
  for example after a crop, it says so.
* **Slice viewer**: **Draw line** (drag) and **Draw path** (click the points) are two buttons, and ⌫ takes the last point back. A button
  pressed again removes what was drawn with it. **Average** shows as a colored band around each cut, and **Line width** as two dashed
  lines.

What works differently
~~~~~~~~~~~~~~~~~~~~~~

* **Change Scaling…** in the menu **Data** opens with no dataset chosen. It took the image in front before.
* With a reciprocal scale, the number typed is the reciprocal one, such as 2π over the distance of the lattice. Before, it was the
  distance itself, and athina showed one over it.
* A range typed from a high to a low number in the Axis dialog turns the axis (**Reverse**). On images the two numbers were put in order
  before.
* **Grab default** and **Apply settings** are called **Get settings** and **Set settings**.

What is said better
~~~~~~~~~~~~~~~~~~~

* **XMC(L)D**, **Normalise by image** and **by stack**, **Combine as complex** and **Stitch Spectra…** say when the two signals are in
  different units, such as nA and pA: the values are not converted. The **Angle histogram** (**Only where**), **XMC(L)D** and **Normalise
  by stack** say when the layers of two scans cannot be compared, such as mT and T, and are paired by their number.
* **Fit maps** and **Moment maps** with binning say in the status bar how many pixels are not of the same camera pixels at all energies:
  uneven light there can pass for a line.
* **Angle histogram**: when the map for **Only where** does not fit the image, the window says that all pixels count. A series of a
  complex dataset's phase takes the other complex datasets that are selected, too.
* **Domain polar plot**: when no size map is chosen, the box says why. The smoothing takes an odd number of bins, and the box shows the
  number used.
* **Convert Angles to k…**: the dialog says at once why a choice cannot be converted. The range of k shown for a deflector map away from
  normal emission was too large, and one energy far off could hide or cause the warning about energies above the Fermi level.
* **Peak fitting…**: fixed edge steps hid that the areas are uncertain from the noise at the ends of the background.
* **Calibrate…** showed shifts below 0.0005 eV as 0, and lines close together had the same text.
* Pair labels disappear after a console line that may have moved the pairs; they named the wrong images.
* **Scan List**: a long gap in the running numbers of a scan is told, a series with both .tif and .tiff files is imported whole, and files
  that are gone or of another kind are named. Images of which only a part was written are counted in the status bar.
* **Robust PCA** records the solver, the patch size and the sparse fraction of what was really done, and says what is not reached when it
  has used up its iterations. **Cancel** in the last step gives no result.

Other corrections
~~~~~~~~~~~~~~~~~

* **All chunks**: every command whose result would take more than half the memory (**Combinations**, **Resample** …) is refused before it
  starts, as for one chunk. It began and could fill the memory.
* Drift correction onto another image ended in an error when most of its pixels are 0.
* **Calibrate…**, every open fit: **Undo** in one window removed or left the notes of other datasets.
* **Fit maps** left a pixel with a missing reading empty although its other energies were enough.
* Notes of scans: a column of your own named "Notes 2" is no longer written over, and when two people write on one scan in the same
  moment, both texts are kept. When a sign such as Δ gives a plain CSV file from Excel two kinds of letters, the line below the list says
  so.
* **FFT filtering**: an outline begun on one layer was closed by the first click on the next.
* **Measure** gives the distance on an FFT whose axes are in 1/nm and 1/µm. In a profile it kept its scale when uneven points were made
  even over the same range.
* **Slice Viewer**: the names of the points of a path stay with them on an axis of large numbers (times) and when two points are dragged
  together. Saved curves keep the unit of the signal, and a value box shows enough digits to tell long times apart.
* **Arrow Map**: where coordinates repeat, the arrows and the grid lie on the pixels as the image draws them.
* **Fit XMLD Map…**: the maps of the offset and the amplitude have the unit of the measured values. **Inspect XMLD Fit** keeps the error
  of K1 for a pixel without a wave, and calls its angle uncertain.
* **Particle analysis**: after **Export CSV** the same particle stays chosen in a sorted table. **Moment maps**: the dialog shows a split
  changed just before.
* NeXus: the same counts over two axes, such as kinetic and binding energy, give two spectra.
* Python console: photon energies typed as an array inside a dictionary were not kept, and nothing said so.
* The macro of an **Interactive XMC(L)D** result with both a shift and a warp gives slightly other values than a result saved before: w2
  is interpolated once instead of twice, which is nearer the truth.
* The manual said that a number divided by zero in **Calculate** has no value. It is infinite, as in Igor.
* **Save Experiment** lost log axes, transforms and the grid of an open graph of saved profiles, and the marks and scale of **Measure**.
  **Duplicate Graph** lost the grid, and the marks and scale of Measure. Both keep them now.
* ``SetScale`` of several 1D datasets in the console left their graph with a range from the old to the new places. A graph that showed all
  its curves still does.
* A cursor dragged along a curve skips points without a value. It vanished there.

1.81.7 — 30 December 2026
-------------------------

Corrections only, from six independent reviews: baselines, backgrounds, fits, energy calibration, field loops, stitched spectra, maps of
angles, normalisation, exports and rotation. On Windows, a drift correction no longer takes minutes beside other programs.

Check these results if you have used them
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These could give a wrong number without a word:

* **Baseline…**, the **Auto** tab: when the fit of a curve (gauss, lor, dblexp …) failed, the starting guess was subtracted and saved as if
  it had been fitted, or spoiled the steps after it. A step that stops short now counts as far as it came. If the last one does, the
  window says so and there is nothing to save. A curve with more parameters than there are different x values is not fitted.
* **Baseline…**, the **Auto** tab, **Chebyshev** and **Chebyshev2** with few energies, some of them measured twice: one of many
  curves came out, and a peak of 5 under a mask became 17. The order is limited by the number of different energies now, as in **poly**.
* **Baseline…**, **arc hull** and **hull spline**, when the first or last energy was measured twice: the hull could stand on the higher
  reading and cross the lower one, depending on their order. Without **Pre-smooth** it is below both now (above both, with
  negative peaks).
* **Background…**, **Shirley (data)** in **Peak fitting…** and in **Fit maps**: when the iteration ended with no area left between the data
  and the background, a flat background came out as "converged", without the step. It says "not converged" now.
* **Background…**, **Tougaard** with **Scale to endpoint**: when no scale B brings the background to the other end, the value in the greyed B
  box was taken. The window says so now and there is nothing to save; **Peak fitting…** and **Fit maps** say that this background
  is not to be trusted.
* **Peak fitting…** with a background from the data and an **Edge average** so large that the two ends share points: the uncertainty of the
  areas that these ends cause was wrong (12.5 % where it is 5 % in a test). Shared points count once now.
* **Calibrate…** from a **Peak fitting…** window that was open while its dataset was given other energies (**Change Scaling…**, ``SetScale``)
  or other points (``DeletePoints``): the shift was a number of the old axis. After eV became keV, 0.32 eV moved the dataset by 320 eV,
  and on kinetic energies, or with the start and the end exchanged, it went the wrong way. Such a fit moves only itself now, and stays
  where it is when the dataset is moved from another window. athina says so.
* **Peak fitting…** on a set: coming back to a spectrum that was given other energies after its fit, the old line stood on the new
  axis. **Save fit** gave a peak of 13.6 instead of 100 in a test, or nothing. That spectrum starts anew now, from the model of the
  one shown before, and the table of results says why.
* **Calibrate…** and **Calibrate energy…** with **Fermi edge** as the reference: a flat curve, a straight line, noise alone or a smooth
  slope gave an edge, and a shift. A step has to stand out of the noise now, inside the range, and may not be wider than it.
* **Calibrate energy…**: when a stronger peak lies just more than 3 eV from the reference line, and the energies are far apart, that peak
  could be taken for the line (by 4.7 eV wrong in a test), and a line just inside could be missed. The centre of the fitted peak counts
  now. A shoulder that cannot be told from the peak beside it gives no line.
* **Save fit** in **Peak fitting…** left out a component with the name "data" without a word. The curve of a component whose name is
  taken (data, normalized, fit, background, or that of another component) gets a number now, "data (2)", also in **Export**.
* **Smooth…**, **Loess**, on a field loop: when the value (or the field) at the turn was missing (NaN), the two branches were averaged
  into one there. Branches at −1 and +1 became 0.
* **Apply to all** with **Loess**, first made on an energy scan: the field loops of the same set lost the difference of their
  branches (−5 and +5 became 0). The axis of each spectrum decides now.
* **Region mean** and **Region max** (also **Trace calcs** of the marquee): a point at the end of the region could be left out by rounding
  (0.7 and 0.7000000000000001), more often with **Log X**. With the peak there, the maximum was 1 instead of 100.
* **Expression** and **Normalise to profile…** with angles as w2, when w1 and w2 have different x values: at a point that both have, w2 could be
  a full turn off, and ``w1 - w2`` of the same angles was −360° (−180° for axes) instead of 0.
* **Expression**, **Normalise to profile…** and the mean of curves, when the x values of two curves differ only by rounding: the first or
  last point could be without a value.
* **Stitch Spectra…** and **Stitch Layers…**, matched by a factor or an offset, when values are missing (NaN) inside the windows: energies that
  only one window had measured changed the factor. Two windows without a single common point were matched too, the signal became half as
  strong in a test, and the sentence said that the overlaps agree. Only common points count now; fewer than eight are not matched, and athina
  says so.
* **Stitch Layers…** called an even detector uneven, and advised to correct it, when the start voltages were only a part of a pixel apart. The
  correction was noise, and made the spectrum 18 times worse in a test. The curve has to be clearly more than its error now.
* **Stitch Spectra…**, left open while a dataset was changed so that a missing value got an energy of its own: **Save Spectrum** saved the
  result of before, with a number where nothing was measured.
* **Stitch Spectra…** with **Join** at the middle of the overlap: when two spectra begin or end at the same energy, one of them could be left
  out completely, depending on their order.
* **Combine stacks → 4D**, **Make stack**, **Append**, **Insert** and files opened as one stack, with maps of angles of which one runs from
  −180 to 180° and another from 0 to 360°: together they were taken for a phase that goes on, and **Average chunks** and **Average stack**
  gave 0° for 179° and −179°, while the status bar said "circular means". All angles get the range of the first map now, and the status
  bar says so (``MakeStack`` in the console prints it). Make such averages again.
* **Make stack** from unwrapped phases: the stack did not know that they are unwrapped, and 0.3 and 5.9 rad averaged to 6.24 rad instead of
  3.1 rad. An unwrapped phase joined with angles that wrap had one mean or the other, by the order of the datasets. The result has no unit
  now, and the status bar says why.
* **Centre histogram** of an image that has nearly everywhere the same value: one saturated pixel moved the whole image, by 160 counts in a
  test.
* **Normalise by stack** with the average of layers N1 to N2, and ``Normalise(w, ref, layers=(N1, N2))``: the average ignored that angles
  wrap, and where one of the layers had no value at a pixel, the others alone were its average. It is the image of **Average stack** now:
  empty there, and layers without any value are left out and named.
* **Normalise by line**, and ``Normalise`` in the console, of a single image by a spectrum with a single energy: another energy (900 eV for
  an image at 700 eV) was taken without a word. It is refused now, as for stacks.
* ``area`` and ``faverage`` of a curve with several values at one x (a spectrum scanned up and down, or two regions that meet at one energy):
  the area of two parts was not that of the whole, and a reversed curve had another area. In a scan up and down, and in one with
  several readings at every energy, readings at one energy count as their mean now. In other curves they are a step: the first belongs to
  the part before, the last to the part after.
* **Export > Image/stack…** as PNG, JPEG and the like: when the JSON file with the metadata could not be written (a full disk), the new
  picture stood beside the metadata of the old one. Both stay as they were now, and so do a notebook and its pictures exported as Markdown.
* **Export > Image/stack…** and ``Export`` in the console wrote over a JSON file whose picture was no longer there, without a question.
* Exports, figures and tables written over a file in a folder where no new file can be made: when that failed (a full disk), the old file
  was lost. It keeps what it held now.
* **Rotate image…** by 90° of an image whose x and y steps are very different: the pixels could come from a place up to a hundredth of the
  larger step beside the one on the axis, 1.5 rows in a test. An image narrower than one step after the turn came out without any value;
  it is one column now.
* **From History**, **Check**: a time axis in seconds since 1970 could be 3 seconds off and still be called the same. Complex values of which
  only the imaginary part is there were called the same with the opposite sign.
* **t–z map**: its values were rounded to about seven digits, so a sum of 26 214 401 counts lost its last count. It has the numbers of the
  **t profile** now.

What is said better
~~~~~~~~~~~~~~~~~~~

* **Stitch Spectra…** and **Stitch Layers…** with **Correct small energy shifts**: when the correction moved a spectrum so far from
  the next one that too few common points were left, a Python error stood in place of the result. The spectra are stitched now, and
  the status says which parts are not matched to each other.
* **Stitch Spectra…** says in orange where all spectra have a gap inside, and warns of different photon energies only when the ticked spectra
  have them. The history of the saved spectrum agrees with the sentence now.
* **Centre histogram** did not say that the histogram has two peaks for large images of more than 500 000 pixels with a fine pattern of
  vertical stripes: it looked at every second column only.
* **t profile** and **t–z map** with **Summed ROI intensity**: when more pixels have no value on some chunks or layers than on others,
  the sum changes with their number. The text under the t profile and the status bar say so now, as the Z profile does.
* **Peak fitting…** and the Fermi edge in **Calibrate…**: a line (or edge) narrower than about two steps of the energies hangs on a single
  point, which does not show its noise. In counts the ± came out many times too small (3 times for a line of 1000 counts on 100, 10 times
  for one of 10 000). The text under the graph says so now; the numbers are the same.
* **Fit maps** counts a width that reached its limit also in pixels without values at the ends of the range, and no longer counts the
  unused own width of a line that takes its widths from another line.
* **Baseline…**, the **Manual** tab: after a fit that failed, the text and the saved record no longer call the curve fitted.

What is faster
~~~~~~~~~~~~~~

* On Windows with numpy 2.6 a drift correction could take minutes in place of seconds while other programs were at work, on processors
  without AVX-512. The results were right. The app to download has an older numpy, without this fault.

1.81.6 — 29 December 2026
-------------------------

Corrections only, from two independent reviews: the console, the averages, tables in text files and Loess. This version is
not on PyPI; its corrections came there with 1.81.7.

Check these results if you have used them
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These could give a wrong number without a word:

* ``ImageTransform/P=0 flipRows`` and ``flipCols`` in the console, on 4D data: every layer of every chunk was turned round, not the one
  asked for, and also for a layer that is not there. /P is for one layer of a 3D wave; 4D data are refused and stay as they are.
* ``Histogram/A`` in the console adds to the counts of an earlier histogram. With ``/DEST`` it replaced them. With other bins it added counts
  of different bins, or replaced the old ones if the number of bins was another; this is refused now. After ``/C`` (X at the centres of the
  bins) the next counts were taken half a bin away, and a histogram of one bin forgot how wide it is.
* ``Integrate/P`` in the console, of a wave with one point, took the step of its axis. In points it is 1.
* ``ImageStats/BEAM`` in the console gave infinity for a layer with an infinite pixel in the region. Such pixels are left out, as they are in
  the statistics of one layer.
* **Average** in **Filter…** and **Flatten…**, and ``MatrixFilter avg`` in the console: beside a pixel more than about 10\ :sup:`15` times
  brighter than the others, the average could be 0 in the rest of its row. Each average knows only the pixels of its own window now.
* **Text and CSV files** (with commas, semicolons or tabs) with a line break inside a cell in quotes, as a note can have: the lines of the note were read as rows of the
  table. A note with a line ``701,99,Co`` gave a point at 701. The whole cell is one text now. This holds for **Load**, ``LoadTable``,
  **Import > Table…** and reference spectra. The status bar says which lines with numbers were in quotes, and where a quote does not end.
* A row without values (``,,``) in a table read as **one image** or as **single waves** was left out, and the rows below it moved up. It is
  a row of empty points now, as ``"","",""`` was already. **Load** does the same for a file of one column. Empty lines are still skipped.
* **Loess** smoothing of a curve whose x values are very small (delays of femtoseconds given in seconds) bent a straight line: it lost its
  slope. The result is the same in any unit now.
* **Loess** with robust passes, of a curve of angles, depended on where 0° is, by up to 2.6° in a test: the cosine and the sine of a point
  had different weights. A point has one weight now, by its distance from the smoothed direction.
* **Apply to all** with **Region max** or **Region mean**, and formulas with ``w2``, for curves in different units with very large x values
  (times counted from 1970, in s and in ms): the point beside the region was taken, too, and points of ``w2`` were moved by up to 1.6 ms.

1.81.5 — 29 December 2026
-------------------------

Corrections only, from an independent review of 1.81.4.

Check these results if you have used them
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These could give a wrong number without a word:

* **Fit all** of **Peak Fitting** took the energies of the model for those of every spectrum of the set. A spectrum in meV or keV beside one
  in eV was fitted at another energy, and the model did not fit the axis when such a spectrum was shown. The model is converted now, as in
  **Fit Maps**; an axis that names no unit is in eV, as everywhere in the window.
* **Make element map** from intensities averages some layers at each energy. A pixel without light on one of them had a value, from the mean
  of the others. It has none now.
* **Resample** with **Cubic**: a pixel without a value was filled from the pixels beside it in the image, and the spectrum there got ripples
  of theirs. It goes through the values of its own row, column or spectrum now.
* **NeXus** files whose counts have an offset or a scaling factor were read in single precision before these were applied:
  100000001 − 100000000 gave 0.
* **Spectral PCA**: an I₀ file with a missing reading (an empty cell or N/A, or nan below column names) was taken with a straight line over
  the gap. It is refused.
* **Normalization** by points: at a point beside an energy that was measured twice, the level was that of one of the two readings, whichever
  came last. It is their mean.
* **Signed** domains: at a threshold of 0 a pixel that is exactly zero was positive, and a whole image of zeros one positive domain. It is
  neutral. With **Fill holes**, a pixel between two holes counted for one of them only, and a hole could get the wrong sign.
* **Arrow map**: where the directions in a block cancel, it had the direction of a rounding error, in the picture and in the CSV file.
  Binning and the other averages gave none there already.
* **Magnetization map**: at the edge of the image, one neighbour could count up to four times for a direction that is known. A pixel needs
  half of its neighbours with a known direction: 4 of 8, at the edge 3 of 5, in a corner 2 of 3.
* **Quantify, Peak Fitting and Fit Maps**: the area of a very narrow line with long tails (Lorentzian, Voigt, Doniach–Šunjić) in a wide
  range came out too large (0.8 % for a Lorentzian of 0.015 eV in 1200 eV).
* **Reference fit**, **Error maps** with **Not negative**: where an amount is held at 0, the errors were up to twice too large.
* **Remove phase ramp** and the second derivatives and curvatures, and ``FindPeak`` in the console, took steps that differ by less than 2 %
  for even ones. That left up to 3° of the ramp, and a curvature in a straight line.
* **Second derivative** and **Curvature (1D)** along an axis that turns back (a scan up and down again) gave infinity, or a very large
  number, at the turn. They refuse such an axis.
* **Line profiles** beside an image with only one row (or column) gave the values of that row.
* **Stitch Spectra**: of two readings at one energy with one missing, the good one was kept, but a point beside it was lost.
* ``FFT`` and ``Histogram`` in the console, with a range that ends before the first point (94 to 97 eV of a scan that starts at 100 eV),
  took the beginning of the wave. The FFT is refused and the histogram is empty, as beyond the last point.
* **ROI stats** of a single pixel gave 0 for the standard deviation and the error of the mean, Interactive XMC(L)D 0 for the first, and
  **Spectral PCA** 0 for a cluster of one pixel. One value has no spread: they say nan now.
* **Spectral PCA** of a constant image, centered: the rounding of the mean was a component with 100 % of the variance.
* **Plot Options**: **Power Spectrum (FFT)** of a curve whose x turns back, or does not change, gave wrong frequencies or an error. The
  curve is left out now, and the window says why. **Downsample** could hide a peak where the x in the middle of its points is missing, or
  show one that lies beside a logarithmic x axis.
* **RGB composite…** on a saved class map did not say when pixels that had no value then have one now.
* An animated PNG with 16 bits in color, or in gray with transparency, is read with 8 bits. athina says so now.

These could lose data:

* **Scripts**: an array with a mask given to ``replace`` was not copied. Changing it later changed the dataset.
* Scripts that changed a coordinate that is not an axis, such as a temperature beside the field, left the experiment without unsaved
  changes: athina closed it without asking.
* **Scripts and macros**: a dataset with a monitor named ``x``, ``y`` or ``z`` beside its energies lost all its axes. It keeps them (the
  monitor itself is not stored with a stack). An axis with labels (``cp``, ``cm``) no longer costs the others theirs.
* **Profile as TXT** wrote whole numbers above 2\ :sup:`53` (9 × 10¹⁵) with a wrong last digit.
* Copies of a dataset shared the lists in the attributes of its axes: a change in the copy changed the original.

The rest:

* **Load Table**: two tables of a JSON file could have the same name, and only the first could be chosen.
* **ROI stats** of very large or very small values (10⁸⁰, 10⁻⁸⁵) ended in an error, or had no kurtosis.

1.81.4 — 29 December 2026
-------------------------

Corrections only, from two more independent reviews.

Check these results if you have used them
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These could give a wrong number without a word:

* **XMCD Sum Rules and moment maps** of two stacks: a pixel with a value in only one of w1 and w2 at an energy, as a drift
  correction leaves them at the border, counted in one mean only. In uneven light that made a dichroism, and moments, of nothing.
  Such a pixel is left out of both at that energy, in the spectra of a region and in binned maps, and athina says how many.
* **Moment maps** took one image where w2 has two at the same energy, and left out the other. They refuse it now, as they did for w1.
  The spectra take the mean of the two.
* **Fit Maps**: where a pixel has no values on a line, the line got the height it started from, and every area % followed it. Both stay
  empty now, also where only the far tail of the line has values. So do all maps of a pixel with too few points for a fit: the lines
  with a fixed height were filled in.
* **Fit Maps** offered stacks in meV or keV for a fit in eV and took their numbers for eV, and dropped the imaginary part of complex
  stacks. The energies are converted, and complex stacks are not offered.
* **Area % and atomic %** with a line below 0: shares above 100 % or below 0. There is no percentage now, in **Fit Maps**, in the
  table of **Peak Fitting** and in **Quantify**, which says which line it is.
* **Average** of the console, of macros and of scripts gave no value at all when one layer was empty. The layer is left out, as **Average
  Stack** always did, also in the macro of **From History**.
* **Average** on a graph took a spectrum scanned up and down in energy for a field loop, and paired energies that lay beside each other.
* **Formula** with two field loops used a value whose field is missing for the field of the other loop.
* **Angle Histogram and Domain Polar Plot**, angles in degrees and a bin width like 7.2° or 1.2°: angles that are one axis (7.2° and
  187.2°) went into two bins.
* **Stitch Images** with maps of angles: where opposite directions cancel, the map had the direction of a rounding error. It has no
  value there now.
* **Convert Angles to k** kept the saved drift correction: **Apply saved** then moved other data by pixels of angles.
* ``Crop`` and ``Resample`` of the console, the layer of ``crop``, ``filter`` and ``edges`` in scripts: 1.9 became 1, and True layer
  1. They must be whole numbers, as for ``Bin`` and ``SelectLayers``.
* **Calculate OD** with a complex dataset as I₀ used its real part. It is refused.
* **Edit Data**: 1e400 was stored as infinity, and 1e-400 as 0. Neither is taken now.

These could lose data:

* **Headless alignment** (``pyathina.batch_align``) with an output name in ``.NPY`` wrote ``.NPY.npy``: that could be the input, or the
  file of the shifts. Every result goes exactly where it was asked to.
* **Save** of an experiment: when data read on demand were replaced by the same data turned round, the original was saved turned
  round, too. Changes of complex values whose other part is missing (NaN) were not seen, and got lost.
* Whole numbers above 2\ :sup:`53` (9 × 10¹⁵): athina's own TIFF files changed some by one count when they were opened again. In **Edit
  Data**, a fraction typed into one cell did that to other cells; athina asks first now.

The rest:

* **Smooth** with custom coefficients depended on their size: with all of them multiplied by one number, a point at an end was missing, or they
  were refused.
* **Combine into 4D** did not say that the energies differ when a fine scan was shifted by some steps.
* **Moment maps** of images with one row or one column ended in an error. The dialog says that they need 2 × 2 pixels.
* **Headless alignment** did not say that it drops fractions very close to a whole number.

1.81.3 — 28 December 2026
-------------------------

Corrections only, from an independent review. These could give a wrong number without a word:

* **Calculate OD** with a dataset as I₀: a stack of other energies and one row or column could be taken as an image, and an image of
  one row as a spectrum. Both are refused now. Where an energy of I₀ or of the stack was missing, nothing was compared, and an I₀
  recorded the other way round was not reversed: athina says now which one is missing. An I₀ exactly half an energy step off is refused, as
  the manual says. **Normalise by line** pairs in the same way.
* **XMCD Sum Rules and moment maps**: with the **L₃ | L₂ split** between two measured energies, p and the spin moment were slightly
  off, most where the steps are wide and the XMCD changes much from one energy to the next. A split at a measured energy gave the right number.
* **Apply saved**: a dataset that was corrected for drift, cropped or binned, resampled to its old size and corrected again offered
  saved corrections that did not fit. It has none now, as after cropping alone.
* **Curves of angles** in **Average** and in Formula: where a curve had several values at its only energy, their plain mean was taken: 0°
  for 89° and -89°.

1.81.2 — 28 December 2026
-------------------------

Corrections, and one change in formulas. The search tried the newest parts together with the older ones, compared every ± with
simulated measurements and the screen with the data, and worked on very large stacks.

log is base 10 in every formula
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In Image Calculation, in the Expression of a curve, in Fit XMLD Map and in ``Formula`` of the Python mode, ``log`` was the natural
logarithm. It is the one of **base 10** now, and ``ln`` the natural one, as in Igor and in athina's Igor console. ``log10`` is no
longer a name in formulas. Where you typed ``log`` and meant the natural logarithm, type ``ln``. NumPy's ``np.log`` stays the natural one,
and the optical density is -ln(I/I₀) as before.

Check these results if you have used them
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These could give a wrong number without a word:

* **Import Table and LoadTable** left out the lines above a comment, a text or a short line in the middle of the table, and the
  first points of a file with a shorter header. The status bar says so now: set **Numbers from line**, or ``first=``.
* **Thousands in text files**: where 1.250 was read as 1250 in one column and 32.668 as 32.668 in another, only the first was said.
  Now both are.
* **Interp2D and Interp3D** on a map of angles gave 0° between 178° and -178°. They take the short way now.
* **RGB composite**: closed, and opened again after one of its maps had changed, it kept the old levels and thresholds, so the shares of
  the classes were wrong.
* **Plot Y vs X** over a wave of kinetic energies was fitted as if they were binding energies.
* **Curves that go back and forth**, such as field loops: ``area``, ``faverage``, ``interp``, ``x2pnt`` and ``w(x)`` gave the value of one branch or of
  neither. They refuse them now; ``area`` and ``faverage`` still take a spectrum scanned up and down.
* **Display y vs x** in the Igor console replaced the first curve when the waves in another folder had the same names.

How well a result is known
~~~~~~~~~~~~~~~~~~~~~~~~~~

* **XMCD Sum Rules**: the ± from the noise was up to 20 % too small or too large, and is right within some 10 % now.
* **Calibrate** says when the ± of a Fermi edge is too small, as in a spectrum from an image of the dispersive plane.
* **Peak fitting** of a normalized XAS spectrum says that the ± of the heights leave out the error of the edge step, and how large that
  one is.
* The manual says what the ± of **Zero in ROI** and of the sum rules leave out.

Large data
~~~~~~~~~~

* **Filter, Threshold, Edges, Second Derivative, Resampling** and **Segment Domains** of a stack show their progress and can be
  cancelled. athina did not answer until they had ended.
* Resampling, Binning and Second Derivative need much less memory. Flip Stack, live Z and plane profiles, Loess smoothing, and saving an
  experiment of thousands of datasets are faster.

Other corrections
~~~~~~~~~~~~~~~~~

* **Tight** on a zoomed image sets the automatic contrast from the pixels you see.
* The spline **Baseline** works when an energy was measured twice.
* **From History** says that a curve of Plot Y vs X was made of two datasets.
* **Rotate Image**: the tooltip of Save Copy has the right name after a rename.

1.81.1 — 28 December 2026
-------------------------

Corrections only. The search did whole measurements with a known answer, from the raw files to the number.

Check these results if you have used them
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These could give a wrong number without a word:

* **A series whose first file has no number** (``w.tif``, ``w1.tif``, ``w2.tif``) was stacked with that image last: energies went
  to the wrong images, and an XMCD of ``Co.tif`` and ``Co 2.tif`` changed its sign. It comes first now.
* **Two scans at other energies**, or with pixels of other sizes, were combined by number without a word in XMC(L)D, Image
  Calculation, Normalise and Stitch Images. They still are, and the status bar says so, with the first layer that differs. Plot Y
  vs X says it, too.
* **Slice viewer**: -300 meV typed on an axis in eV was taken as -300 eV. The unit counts now, and one of another quantity is refused.
* **Calibrate**: typing the very number that the box showed, rounded, as the reference was ignored: up to 5 meV. The box takes a
  third decimal now.
* **Undo of an energy calibration** also shifted energies that you had typed since in Change Scaling. They stay now.
* **Stats** in Interactive XMC(L)D and in the interactive image calculation counted the border where a shifted w2 has no data, in
  the result only.

Other corrections
~~~~~~~~~~~~~~~~~

* **From History**: after two datasets made on one console line the macro could start from the wrong file; for data divided by I0
  from a text file with several columns it stopped, or took another column; for STXM scans and SoftiMAX ptychography maps it
  asked for the wrong files.
* **Number boxes** read the minus sign that athina itself writes (−0.32), typed or pasted, and refuse -5 where only positive
  numbers are allowed, instead of taking 5.
* **Make stack** says when the layers are only numbered because the parts have energies in other units.
* **Combine as Complex** takes two images of the same pixels when one has its axes in nm and the other in µm.
* **Console**: an operation on several waves that refuses one of them changes none; ``Differentiate``, ``Integrate`` and
  ``Reverse`` take several waves that each have their own ``/D``; ``Smooth/M`` takes an empty wave.
* **Saved graphs and figures** of 4D data say that their layer is gone also after layers and chunks were swapped.
* **Scan list**: the start voltage under the images has all its digits. In the Python console a wave shows the ends of its axis
  as they are, not rounded.
* **Installed app**: an update that does not start is put aside, and its folder now always goes at once.
* When there is not enough memory, **Split to folder** leaves no empty folder, and **Convert Angles to k** no waiting cursor.

1.81.0 — 28 December 2026
-------------------------

* **Nine menus in place of seven**, so that things are easier to find: File, Edit, **Data**, Image, **Profiles**, Analysis,
  **Graph**, Window and Help. The keys are the same, and Search Commands (⌘K) finds everything as before.

  * **Data** has the two groups that were in Edit (Make and Edit Data; Scaling, Angles to k), and 4D Data, which was in
    Analysis.
  * **Profiles** came out of Image. **XMC(L)D** stands directly in Analysis > Magnetism.
  * **Graph** takes the place of View, with Duplicate Graph, Save Graph and Saved Graphs, which were in Window. Stitch Images
    and RGB Composite are in Image: they make new data.
  * If you arranged the menus yourself (Windows and Linux), Graph stands where View was.
  * New in **Graph**: **Axes…** and **Legend**, for the graph or image in front.

* **Import Table** (**File > Import > Table…**) for text, CSV and JSON files where you want to say what is what
  (:ref:`import-table`): see the lines of the file, choose X, Y or Leave out for each column, take the names from a line by a
  click on its number, and load curves, single waves or one image, from several files at once. In Python mode and macros it is
  ``LoadTable("loop.csv", x=0, y=[1, 3])``. **Load** reads the usual files by itself, as before.
* **Plot one curve against another** (:ref:`plot-y-vs-x`): select two curves in the Data Browser, then **Graph > Plot Y vs X…**
  or right-click.
  ``Display signal vs field`` in the Igor console does it, too: until now it left the ``vs`` out.
* **Interpolation in the consoles**: ``Interpolate2`` as in Igor, with straight lines or a cubic spline. ``Interp2D`` and ``Interp3D``
  work in Python mode, too, and give the value of a pixel that lies beside an empty one.

The rest are corrections. The search compared everything that was corrected since 1.80.0 with 1.80.0 itself, and went on in parts
that the earlier ones had not reached.

Check these results if you have used them
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These could give a wrong number without a word:

* **Files named after an energy, voltage or temperature** were joined in the wrong order when the numbers have decimals or a
  sign: 700, 700.5, 700.25, 700.75. Now 700.25 comes before 700.5, and SV=-2 before SV=1.
* **Text files**: in a tab-separated file with blanks between the thousands, 120 137 was read as 120 when all numbers of the column
  are that large. One column of numbers such as 0,95 and 1,02 was read as two columns, and "700,500" in quotes as 700500
  where the other numbers show decimal commas. Where nothing in the file tells, the status bar says how it was read.
* **Exported figures**: a scale bar, text or color wheel that stands across the edge of the image in the window was cut off. A
  bar of 2 µm could come out little more than 1 µm long. Check figures with empty space beside the image.
* **Fit Maps with free positions or widths** and too few energies made maps with arbitrary areas. It says so now. After
  **Restore from Backup** took an energy calibration away, the maps of another stack were fitted at shifted energies.
* **Particle analysis with a rolling ball**: one dead pixel beside particles of strong contrast still replaced them by a false one.
* **RGB composite**: after layers of a saved composite were removed or turned round, the names of the elements stood on other maps.
  A composite saved so by 1.80.4 or earlier keeps the wrong names: make it again.
* **4D data**: a figure panel or saved graph could show another image after **Swap z and t** with a new scale or a Restore.
* **Scan notes** could go to another image, or off the list, when a folder was read in another time zone after its files were
  renamed. ``ScanNotes.csv`` has a further column, **UTC offset**, for notes typed with this version.
* **Python console**: a phase, a mask or class numbers (``np.angle``, ``np.where(w > 3, 1, 0)``, ``np.digitize``, ``w > 3``)
  carried the unit of the data they were made from. The values were right.

Fixed
~~~~~

* **Macros from History** keep the layers of resampled 4D data, start from the raw file also after a line typed in the console, and
  do not mix up datasets of one name in two folders.
* **Sum rules**: spectra of La and Pr are not taken for those of Ni and Cu any more. Fitted moment maps no longer report right
  pixels as having another shape when w1 and w2 were measured at different energies. Find points adds no empty Undo step.
* The **scan list** says when its preview and curve show only the first of several images in each file.
* **Spaces**: a panel opened on its own stays visible in every space. The manual says which windows belong to a space.
* A damaged settings file no longer keeps windows, panels or graphs from opening.
* The **Photoemission Database** shows its energies whole: 1253.62 eV could be read as 253.62. With large system text the words
  in some dialogs are not cut.
* On Windows and Linux, tips and messages name the keys of that keyboard, such as Ctrl+Z.

1.80.4 — 28 December 2026
-------------------------

Corrections only, from a search in parts that earlier ones had not reached.

Check these results if you have used them
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These could give a wrong number without a word:

* **TIFF files with three or four images saved by a Python script** (tifffile, scikit-image): they were added up to one gray
  image, as if they were red, green and blue. They load as layers now: load such files again.
* **Peak fitting in spectra of thousands of counts**: a line could be missed, with a far too small area, that was found when
  the same spectrum was divided by a large number. With **Log Y** the handles of the lines stood at a wrong height, and a
  dragged line got it.
* **Quantify** counted lines outside the fit range, and the fits of XAS spectra.
* **Particle analysis** with the threshold **Triangle** found nothing, or pieces of noise, in 8-bit pictures and images of few
  counts.
* **Maps of domains, particles or clusters**: after a stack of them, or the map of clusters of Spectral PCA, was turned, moved
  or resampled, numbers of other domains could appear at the borders. Binning such a map says what its means are.
* **4D data**: the arrow map and the Domain Polar Plot could take the angles or weights of another chunk than the one shown.
* **Angle histogram, One rose per selected dataset** took the first layer of each dataset, not the one its window shows.
* **Saved graphs and figure panels whose window is closed** could show another layer, or the drawing beside its place, after the
  dataset got a new scale and lost layers, rows or columns.
* **Cursor A** read the signal itself when the graph shows its derivative, its Fourier transform or the signal without its mean.
* **Igor console**: Integrate and Differentiate of images of whole numbers stopped at 65535, and falling slopes became 0.
  ``Duplicate/R=[][1]`` and ``WaveStats/RMD=[][][2]`` took all from that column or layer to the last. Of several
  pasted lines, those after the first comment were not run.

Fixed
~~~~~

* **Mouse on images**: a click on the numbers of an axis or on the histogram of a zoomed image no longer moves the layer with
  **Click + advance**, and the contrast can be set while an ROI or line tool waits (a polygon got a false corner).
* After **Plot XPS Profile**, dragging Low KE or High KE moves it; it drew a line.
* **Restore from Backup** after a new scale puts the area, the line and the open profiles back on their pixels, and keeps what
  was drawn since the backup.
* **Autoscale** of a Z profile shows the whole curve also as a Fourier transform.
* The sparse fraction of **Robust PCA** does not depend on the size of the image. In noisy images it is larger than before.
* Set Dataset Scaling of 4D data with a polygon and its t profile open no longer ends in an error.
* A notebook that begins with a line such as ``#5 sample`` is exported with its title.
* The Python console adds up large counts rightly on Windows with NumPy 1, too, and ``area`` works there.
* The manual is right about gray pictures from Export > Image/stack, the Offset of an arrow map with clockwise angles, linked
  layers in **Linked View**, the tabs of Preferences, and ``Load`` of a folder.

1.80.3 — 28 December 2026
-------------------------

* **Report a Problem** by e-mail (:ref:`report-a-problem`): **Help > Report a Problem…**, and **Report…** in the message of an
  unexpected error, ask what you did, add the version and the last error without the names of folders and files, and open
  your mail program with the text. It was a public page that needs an account.

The rest are corrections, from a search in the most important calculations: profiles, XMCD, XMLD, fits, energies.

Check these results if you have used them
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These could give a wrong number without a word:

* **Line profile with a scale of its own** (Scale): Normalize, Mean = 1, Smoothing, Baseline, Background and Peak fitting
  took the distances of before the scale, so a width read from their result was wrong by the scale factor. The graph,
  Save and Export were right.
* **Fit Maps of a stack that was calibrated and then turned round** with Flip Stack: the energies were taken in the wrong
  order, and the areas were wrong. Make such maps again.
* **Fit Maps with too few energies** for the model, or none on one of its lines, gave maps with arbitrary areas. It says so
  now. A value that is fixed in the Peak fitting window stays fixed in every pixel.
* **Peak fitting of a doublet with only its second line in the fit range** (Fe 2p1/2, say): the main line was moved into the
  range, and its area came out as 0.
* **XPS profiles of files whose layers are called photon_energy or start_voltage**: every layer had the energies of the
  first one, and the binding energies of the others were wrong.
* **Undo of an energy calibration** after the axis was given another unit, or kinetic for binding energies, took the old shift
  from the new numbers, also after Rotate Axes. The dataset stays as it is now, and athina says so.
* **Calibrate, Every open fit**: a spectrum over E − E_F beside one over binding energies was moved the wrong way.
* **Stats in Interactive XMCD**: the averages of w1 and w2 were taken from different pixels where w2 has empty pixels or
  was moved. The XMC(L)D image itself was right.
* **Average line of a graph with curves of angles**: of 179° and -179° it is 180° now, and not 0°.
* **Concatenate** of two energy stacks in the console: the layers of the second one got made-up energies, the steps of the
  first one going on. They keep their own.
* **XMLD angle maps in a folder**, in the console: after ``Bin(W('root:raw:map'), 2)`` the color wheel and the arrows started
  at 0. A stack made of such maps starts as the maps do.

Fixed
~~~~~

* **Fit XMLD Map** with an empty image in the series warns again when the light changed or there is only noise.
* **Shift, Drift and Apply Saved Drift** of images of whole numbers give decimals: the result was rounded to whole counts.
  With whole pixels or Nearest neighbor they stay as they are.
* **Peak fitting**: with *Widths: As C1*, a width that the shape of C1 does not have is the line's own, and can be typed and
  fixed. A saved fit with such a line has the same curve; fitted again, it can give other numbers.
* **Normalise by image** counts all pixels without light in its message.
* XMC(L)D within a stack names layers without values. Pair labels name no single pair on the mean of several.
* **Compare** in a profile says when the other image has no values at your line or area.
* The console says why a command such as ``XMCD(...)`` does not work beside a dataset of the same name.
* **Export…** of a graph, and the picture of a plane profile: an earlier file stays when the disk is full, and you are told.
* **FFT** and **Bin** of large stacks show their progress and can be cancelled.
* When the memory is not enough, or a folder may not be written to, the message says so and names your file.

1.80.2 — 27 December 2026
-------------------------

Corrections only, found by a search for faults in 1.80.1.

Check these results if you have used them
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These could give a wrong number without a word:

* **Linear background with Edge average** (Background): the mean of the points at each end was put at the last energy, and not
  in the middle of its points. On a sloped background the line lay beside it, and the area around a peak that is not in the
  middle of the range was wrong, in a steep example by 0.6 % with 3 points and by 5 % with 20. **Such areas can differ
  slightly from those of before.** On a flat background nothing changes, nor do Shirley and Tougaard.
* **dy/dx in the Plot Options of a graph**: each slope is drawn between its two points. An edge read from it was half a step
  off, to opposite sides for scans up and down. The **Average** line and curves added to the graph are slopes now, too.
* **Stitch Spectra, Correct small energy shifts**: a shift that was measured but not clear was called "needs no shift", and the
  next window could be placed wrong. The table says *not found* now.
* **Sum rules**: the ± from the noise was up to 3.5 times too large with coarse or uneven energy steps. In a spectrum with a
  part of equal values (filled with zeros, say) it was too small.
* **Interactive XMCD** and **Interactive image calculation** say when w1 or w2 was changed after the window was opened. They
  showed and saved the result of the images before.
* **Maps of directions** (XMLD angle maps) after a drift correction with **Allow rotation**: the arrows kept their old
  directions. athina says now that they are not known: correct the images first, then make the map.
* **Bilateral filter**: one hot pixel changed the result everywhere, and images of very small values (currents in A) were not
  filtered at all.
* **Particle analysis** with a rolling ball: one dead or hot pixel could make all particles disappear. **Edges** with
  Canny found nothing beside a hot pixel.
* **Convert Angles to k** warns in red when most energies would lie above the Fermi level, that is, when they are counted the
  other way. k came out too large.
* **Igor .h5xp files with images of whole numbers**: a difference made in the console's Igor mode had 0 wherever it should
  be negative. Open the file again and repeat the calculation.
* **Python console**: ``w[1] - dark`` keeps the unit, FoVRot and axes of ``w``; it took those of the dark image.
  ``np.where``, ``np.clip`` and the other functions that work point by point keep the axes, too.
* ``session.save()`` in the console, notebooks and macros saves the windows, the drawings and what **Restore from Backup**
  needs. Saved lines could land beside the image after a Restore.

Fixed
~~~~~

* **Figure page**: a click on a tick box in **Panels** ended in an error message ('NoneType' object has no attribute 'flags').
* **Stacks of real and complex images** are complex, and the real ones get an imaginary part of 0. The status bar says so now.
  Show as **Real** shows their values: the magnitude has no sign.
* An **RGB composite** no longer turns black when one of its maps is centred: levels that athina worked out follow the map,
  and levels you typed stay.
* **Centre Histogram** shows its progress and can be cancelled. On long stacks the program did not answer for seconds.
* **STXM scans** with several detector channels: the first is loaded, and the status bar names the others.
* **Macros from History** set all units and names that were typed in Set Dataset Scaling, run for a chunk of 4D data with a
  time axis, and name the console lines that they cannot repeat.
* **Second Derivative**: a curvature can be applied while an empty layer is shown.
* **Arrow Map** says when a map has another number of layers than the image.
* A mask made from an XMLD significance map can be used in the angle histogram. Threshold or Edges on one chunk of 4D
  data no longer renames the values of the others.
* The numbers beside the curves of the Slice viewer are there for values above 9999, too, and those on a log axis over a
  small range.
* FFT filtering shows the transform of images of very small values.
* A figure page says when the Average line of a graph is not on it.
* **All chunks** and a saved global drift reference count as unsaved changes.

1.80.1 — 27 December 2026
-------------------------

Corrections only, found by a search for faults in 1.80.0.

Check these results if you have used them
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These could give a wrong number without a word:

* **Apply saved** (drift) moved the other stack by a part of the drift only, when the first one had been corrected more than
  once and **Save drift metadata** was unticked for one of them, or when it was cropped, binned, turned or given more layers
  in between. The same with a chunk of 4D data that was corrected twice. Now all that moved the images is saved, or
  nothing, and athina says so. To move a second stack alike, use **Apply saved** before you crop.
* **Cumulative** with **Allow rotation**: after one layer that could not be registered, all later layers were turned wrongly.
* **Drift to ref** after the image of the global reference got another scaling: the stack was moved beside its place.
* **4D data**: the FFT filter, Particle analysis and Robust PCA went on with another chunk after chunks were removed or
  swapped with the layers. They ask to be opened again now.
* **Split Stack, Random Sample, Combinations, Change Scaling** and **FFT Filtering** in the menus took the dataset selected in
  the Data Browser. They work on the graph in front now, as the manual says.
* **Measure** on an image with two units: a distance mixed µm with nm, or deg with eV. Units that convert are converted;
  for others you get Δx and Δy.
* **XMLD angle maps** that were cropped, binned, turned or masked in the console: the color wheel and the arrows started
  at 0 in place of the direction of the map.
* **FFT filtering of angles or of a phase**: values near 180° came out near 0°. The directions are filtered now.
* **Unwrapped phase**: profiles over the layers, and averages, could jump by whole turns. Some 4D data gave meaningless values.
* **Remove phase ramp** on an axis with uneven steps left a part of the ramp.
* **Complex images divided by 0**: the imaginary part of such pixels counted as 0. They have no value now.
* **Elmitec images that are not square**: lengths along y were wrong by the ratio of width to height. The file does not say
  which side its field of view belongs to, so x and y are in pixels now: give them with **Set scaling**.
* **TIFF files** with three or four gray channels in each pixel were mixed into one image as if they were colors; they load
  as layers. In CMYK pictures bright and dark were exchanged.
* **Text files**: labels such as 12_1 or 2026_01_02 were read as the numbers 121 and 20260102.
* **I₀ files of one column with decimal commas** (900,25) are read as intensities (Spectral PCA, STXM).
* **Sum rules, Results of the set**: numbers copied after a change from eV to keV were wrong by 1000. Rows made before w1 or
  w2 was changed say so.
* **Peak fitting, Results of the set**: a fit made before its spectrum was changed lost its note, or another spectrum got
  it. Two lines of one name were mixed. In a set with eV and keV, each row names its unit.

Fixed
~~~~~

* Drift correction says when the pixels of an image have uneven steps, so that one shift cannot correct all of it, and when
  x or y of two stacks run opposite ways. The history and the console tell the shifts that were really made.
* A stack cannot be changed from the menus while a drift correction of it is running.
* **Stacks of several NeXus files** keep their energies when some are in eV and some in keV, and the status bar says how many
  more images the files hold.
* **Combine as complex** refuses axes that only look the same (other delays, or µm and m), and asks about the square root
  when you give it a magnitude squared.
* Complex TIFF stacks of three or four images open. **Optical density** takes an I₀ image of one row or column.
* The transmission map of a ptychography scan averages points measured more than once at one position.
* A **scale bar** of 500 nm becomes 0.5 µm, and not 500 µm, when you give the axes in µm.
* **Figures**: arrows of another angle map take the amplitude map of that sample. The arrow map says when only one of its two
  maps was turned.
* Saved graphs and figures of 4D data find their image again after layers and chunks were swapped.
* The fit of moment maps with **Binning** tells the distance between w1 and w2 in pixels of the images.

1.80.0 — 27 December 2026
-------------------------

* **Fewer menus**: 7 in place of 14 (File, Edit, View, Image, Analysis, Window, Help). Every command is still there.
  **Data** is under **Edit**; **Drift** and **Profiles** are under **Image**; **Magnetism**, **STXM** and the Photoemission
  Database are under **Analysis**; notebooks, macros and the Python console are under **Window > Scripts**, and the saved
  graphs are under **Window**. **Average Stack…** asks whether to keep the stack. **Search Commands…** (⌘K) finds each
  command by its old name, too, and shows its new place. On Windows and Linux the menus fit in one row. On a Mac,
  **Enter Full Screen** is no longer in the View menu; the green button of a window still does it.
* **⇧D duplicates the graph in front** (**Window > Duplicate Graph**) with a copy of its dataset: an image, or the graph of
  saved profiles. The new window looks as the first one, and the copy is named as **Duplicate** in the Data Browser names
  it (:ref:`duplicate-graph`). **⇧D was the manual drift before**: now **D** opens the drift panel for both ways, and its
  button **Manual drift** switches that on.
* **Layers in the Preview** of the Data Browser: a slider under the picture, or the mouse wheel over it, goes through a stack
  without opening its window. The number and the value of the layer stand beside it.

Corrections in **Load** of NeXus and HDF5 files, found with the `example files of NeXus
<https://github.com/nexusformat/exampledata>`_:

* The **photon energy of a STXM image** (``NXstxm``) that lies beside the image is taken.
* A **µ** and other signs written by older programs are read: the unit was ``�m``.
* A file whose images are in **another file that is not there** says so at once. It gave images of zeros, which could be very
  many.

1.72.0 — 27 December 2026
-------------------------

* **Experiments are NeXus files**: silx, h5py and other programs that read NeXus show your folders, images and spectra
  under their names, with axes and units, the steps of each dataset and your notes (:ref:`nexus-in-experiments`). Nothing
  changes in athina. Save an older experiment once to add this to its file.
* **NeXus files of others open with their axes**: **Load** takes the images and spectra that the file calls its data
  (``NXxps``, ``NXmpes``, ``NXxas``, ``NXstxm`` or no definition), with units, photon energy and work function. An XPS
  spectrum is ready for Peak fitting, and the layers of an ARPES stack are its energies. **Browse…** shows the other
  arrays of the file (:ref:`nexus-files`). Before, **Load** took every image in the file and no spectrum.
  An axis that the file does not name is taken only where one list leaves no doubt. Otherwise it is numbered, and the
  status bar names the lists it could be: choose one with an :doc:`HDF5 import profile <basics/hdf5_profiles>`, which is
  for images, or name the axes in the file.

  **Check your macros** that load such files: the layers and pixels of an ARPES stack (angle, angle, energy) were counted
  along its first dimension until now, so ``Spectrum(stack, 2, 1)`` gives other numbers today. ``Load`` says so each time.
  A scale factor that the file gives is applied now, too.
* **HDF5 files with many datasets** open much faster: 400 images in one second in place of 20.

1.71.1 — 27 December 2026
-------------------------

Only corrections: no new tools, and nothing works differently than the manual says. They come from a long search with made-up
measurements whose right answer is known.

Check these results if you have used them
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These could give a wrong number without a word:

* **XMCD, Calculate and Normalise of two scans in opposite directions** (energies up, then down), when an energy was measured
  more than once, or plus and minus at each energy: images of different energies or helicities could be put together. So could
  plus and minus at one field, temperature or angle, by the last digit of the value read back.
  Only two to four images over a very small range are still paired by number, since their values cannot be told from
  such scatter: put them in one order yourself.
* **XMCD sum rules and moment maps**, when an image was missing in one stack only: the gap gave a wrong orbital moment. Fitted
  moment maps also showed a false one when w2 was measured at slightly other energies than w1.
* **Calculate OD** and **Normalise by line** with an I₀ in other, uneven steps: its value was taken from another energy, and the
  OD at the edge was too low. Such an I₀ is refused now.
* **Element maps (STXM), stitched images, RGB composites, Overlay** and **Linear drift**, after layers were removed from their
  stack or it was turned round: they went on with other layers than the ones you had picked.
* **Binning** and **Set Equal Lateral Dimensions** with one dataset stored from high to low: the two lay beside each other
  by a pixel or an energy afterwards.
* **Calibrate energy** and the **Fermi edge** in spectra scanned up and down: the line was found about 55 meV too low, or not at all.
* **Peak fitting with a Doniach–Šunjić line**: the ± of FWHM G could be many times too small. A fit no longer blocks the
  program for half a minute.
* **Background** on an axis with uneven steps left up to a sixth of a straight slope.
* **Magnetization map** of very small signals (about 1e-8, as currents in A): the error of the direction was 0.
* **Fit XMLD Map** with a formula of your own on very large values: some parameters stayed at 0.
* **Maps of angles**: Smooth, Formula and wide profiles made false directions where the angle wraps. So did filters on complex
  data that were made from a phase, and means of a phase that had gone through a TIFF file or a t–z map.
* **Python console**: a transposed image (``w.T``, ``np.moveaxis``) was stored un-transposed, and a mirrored stack kept a drift
  correction that no longer fitted.
  A line such as ``r = np.moveaxis(w, 0, -1) * factors`` is now stored as it is shown; it used to be turned back.

Datasets, import and export
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* An energy scan whose start voltage is read back a few millivolts different, or in mV, has its photon energies as z axis.
* A TIFF file exported by athina comes back with all its digits. Pixels at +infinity are white in exported pictures.
* A profile that is twice in a graph is twice there after the experiment is opened.
* Saving, opening and processing are faster in experiments with hundreds of datasets or long histories.

Going back
~~~~~~~~~~

* **Restore from backup** and **Undo** in the console put marks, drawings, typed titles and ranges back in their places, also
  after a turn, a crop or a new scale, and after the image was replaced by one of another size.
* **Apply Saved** keeps the drift corrections that a stack had before, so a third stack can be aligned from it.

XPS and spectra
~~~~~~~~~~~~~~~

* **XPS profile**: saved parameters give each layer its own start voltage again, also after layers were turned or removed.
* The Tougaard background is scaled to the end point for signals of any size.
* **Stitch Spectra** and **Stitch Layers** keep what you left out, fixed or typed when others are removed or turned round.
* **Peak fitting**: calibrating twice, Undo of a normalization, and digits of positions in keV are right.
* **Reference fit** uses the first and last energy after a Shift, and its exported names are as typed.

Images, maps and graphs
~~~~~~~~~~~~~~~~~~~~~~~

* **Particle analysis** and **Overlay** are right on axes with uneven steps; Segment leaves out pixels without a value.
* **Angle histogram** and **Domain polar plot** count the same for radians and degrees, take the right layer of **Only where**,
  and say when one of two maps was turned.
* **Element map** with Average ± layers leaves pixels empty where no light came through, and says how many.
* **Moment maps** say more: dark level, a shift between w1 and w2, leftover drift, or a reference region that is too noisy.
* **Fit XMLD Map** starts from the angles of the stack also in radians. **Combine into 4D** keeps very small steps.
* A name typed in a legend stays with its dataset when the window shows another one. **Figures** and saved graphs do not put
  old titles, ranges or labels on an image that was turned since, and say so.

Consoles, macros and scan list
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **FindPeak** is right on uneven steps; **MatrixFilter** min and max leave pixels without a value out.
* **Run Macro** with a macro from History fills in only the scans you measured and asks for the dark image and the flat field.
* A macro that was run once can still be called in the console, and From History knows the files of a scan of which some
  images were taken out.

1.71.0 — 26 December 2026
-------------------------

New: a graph or an image is made ready for a paper in its own window (:doc:`how_to_axes_legend`). Only the look changes;
the data keep their names and units.

* **Axes**: double-click the numbers of an axis to set its range, ticks, decimals, text size and a frame
  (:ref:`axis-dialog`). **Save default** keeps the style for new graphs. Images, stacks and the Slice viewer have it too
  (:ref:`image-axes`).
* **Titles and legend**: double-click a title or a name in the legend to type over it. Right-click for the legend, also of
  one curve, and drag it where you want it.
* **Subscripts, superscripts and Greek letters**: type ``m_{spin}``, ``10^{-9}`` or ``\mu`` (:ref:`typed-codes`).
* **Drawing on graphs**: ⌘T writes text and draws arrows and shapes on profiles too (:ref:`drawing-on-graphs`).
* **Figures** show a graph as its window does, with its drawing. The same dialog opens there for one panel
  (:ref:`figure-page`).

Also changed
~~~~~~~~~~~~

* **Graphs of curves have ticks inside** in place of grid lines. **Edit > Preferences... > Plots > Grid lines** brings
  the lines back for new graphs.
* **Double-click a curve** of a profile for **Profile Style**. Beside the curves a double-click shows the whole graph, as
  before; ⌘A does so everywhere.
* The graphs of **Peak fitting**, **XMCD sum rules** and the other tools have the dialog and typed titles while their
  window is open.
* A new graph has the keyboard at once, so ⌘T works without a click. To change **Width** or **Source layer** with the
  keys, click in the box first.
* The graphs of all saved profiles show the numbers themselves: 0.4, not 400 with (x0.001) in the title.

Fixed
~~~~~

* **XPS background** opens with the curve of its lower graph in view.
* **Figures** leave room for the exponent of a unit (cm⁻²) in a title at the left or above; it touched the edge of the
  page. Such a figure is now about half a millimeter smaller.

1.70.5 — 26 December 2026
-------------------------

* **Moment maps** (**Maps** in the XMCD sum rules): every pixel is fitted with the spectra shown in the window, one strength
  for L₃ and one for L₂. That gives three to four times less noise than before, and corrects light that differs from place to place.
  Draw the region inside one domain (:ref:`moment-maps`).
* **The ± of each** adds maps of the standard errors.
* **Inspect**, beside **Maps**, or **Magnetism > Inspect Moment Maps**: cursor A on a map shows the spectra and the fit of
  that pixel (:ref:`inspect-moment-maps`).
* The maps as they were are still there: choose **integrated by itself** in the dialog.
* **Inspect XMLD Fit** showed the fit of another pixel when the image under the cursor was given a new scale and then cropped
  while the window was open. It stays on the pixel now.

1.70.4 — 26 December 2026
-------------------------

Corrections only, found by a second long search for faults, this time in the parts that no search had reached yet.

Check these results if you have used them
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Drift correction** of energy scans: at an absorption edge, layers whose magnetic domains the reference layer does
  not show could be moved wrongly, some by many pixels. In raw images with many counts the drift was found one to
  three pixels too small. Both are much better now, not perfect: step through the corrected stack, and if a layer
  jumps, draw an ROI on a particle and correct the drift again.
* **Maps of angles and phases**: a **Z profile**, **t profile**, **t–z map**, the console's **Spectrum** and the mean
  intensity in **Particle analysis** took the plain mean where angles pass the wrap (179° and −179° gave 0°). They
  take the circular mean now, as **Binning** does. Make such profiles again.
* An **unwrapped phase** whose values stay within one turn was averaged as directions by **Binning**, **Average
  stack**, the filters and wide line profiles. It has its ordinary mean now.
* **Unpack to source** wrote layers over the wrong images when layers of the source had been inserted, removed or put
  in another order (**Flip stack**). They go back to their own place now, or athina refuses and says why.
* **Export graphics as PDF or SVG** (color images, and 8-bit gray images): features could stand up to a few pixels
  beside their place on the axes, most in maps with few rows and many columns. Export such figures again.
* **Figure page**: a panel, its color bar and the exported file kept the old color range when the levels were changed
  in a window with axes in nm or with very small values.
* **Graphs of curves with Plot Options on**: with **Power Spectrum (FFT)** and a distance scale, the frequencies on
  the axis or in **Measure** were wrong by the square of the scale. They were wrong, too, for a curve whose x values
  fall, such as binding energies from high to low. **Average** drew a wrong mean for curves with different x or on a
  log axis.
* **Apply to all** in the operations on spectra: a region in eV was taken by its numbers on spectra in meV or keV. It
  is converted now.
* **XMCD Sum Rules** with w1 and w2 measured at different energies: the ± of the moments was up to three times too
  small. The moments themselves were right.
* **Moment maps**: dead or saturated pixels, with the same count at every energy, could get moments of any size. They
  are left out now.
* **Reference fit** (STXM): a shift typed in eV before a stack in keV was chosen was taken as keV: +0.50 eV became
  +0.05 keV, the largest shift there is. It is converted now.
* **Calculate OD**: an I₀ spectrum recorded one fine energy step beside the stack was taken without a word. It is
  refused now.
* **Particle analysis** with a rolling ball: the particles of normalised images, and of others with small values, came
  out too large, in pieces or not at all. Images whose values span 255 or more are as before.
* **Elmitec files** whose images have different fields of view: all had the scale of the first, so lengths on the
  others were wrong. They are shown in pixels now, with a message.
* **Color wheel of an XMLD angle map**: it did not follow when the map was mirrored by **Rotate Axes** or by an axis
  set from high to low, while the arrows did. It follows now; look at the wheel of such maps made before.
* **TIFF files saved under a name ending in .ome.tif** held only the pixel values. They get the energies, scale, units
  and note now: export them again if you need these.
* **Console and macros**: 8- and 16-bit images still wrapped around after numpy functions such as np.clip or np.where:
  np.clip(w1, 0, 200) - 300 gave 65336 in place of -200 for a pixel of 100 counts. **SelectLayers**, **RemoveLayers**
  and session.apply took the wrong layers from a list of True and False. They refuse it now: give
  np.flatnonzero(mask).
* **Python console**, dispersive images: isel, thin, coarsen and interp kept the old energy per pixel for wider or
  narrower pixels, so an XPS profile of the result had wrong energies.
* **Headless alignment** with a ``--dtype`` that cannot hold the values of the file saved wrong numbers: with uint16,
  70000 became 4464. It is refused now.

Fixed: images and maps
~~~~~~~~~~~~~~~~~~~~~~

* **Drift correction** compares each layer with its neighbours, names many more of the layers it is not sure of, and
  says that such a layer *may be* wrong by a pixel or more. Noisy stacks take longer; the bar moves until the end, and
  **Cancel** is usually heard within a second or two. On Windows and Linux, **Cumulative** took about ten times as
  long as it had to.
* **ROI stats** on a map of angles says when the region has angles on both sides of the fold (91° is stored as −89°),
  and gives the mean of the angles below. V_avg and V_sdev stay the plain numbers, as in Igor.
* **Resample** to the nearest pixel, which maps of angles always use, gives the same pixels whichever way the axes
  run.
* **Maps of numbered domains or particles** keep their numbers when drift correction, **Save Moved**, or Shift and
  Warp in the console move them.
* **Centre histogram** finds the most frequent value also with a saturated or hot pixel in the image.
* **Particle analysis**: **Export CSV** measures the dataset as it is now. Perimeter, circularity and eccentricity
  stay empty where x and y have different units.
* **Angle histogram** warns when the map under **Only where** was not turned or flipped like the image.
* **Remove background** with **Drawn profile**, given up before its line was drawn, no longer changes the data when
  you later draw a line for a profile.
* **FFT filtering**: the window no longer says that the filter is applied while it shows the unfiltered image.
* **Marks on the image**: a mark drawn on one layer is taken off when z and t are swapped, and the mark of a saved
  profile when its image is turned or flipped, or loses rows or columns in the console. Both stayed on the wrong
  pixels. **Restore from backup** brings them back.

Fixed: curves and spectra
~~~~~~~~~~~~~~~~~~~~~~~~~

* **Plot Options** of a graph: the axes of a line profile with a distance scale have the right numbers, and all their
  ticks with **Log X**. **Measure** works with **Power Spectrum (FFT)** on. FFT and **dy/dx** can be on together,
  **Subtract Mean** works on a curve with a missing point, and **Clip to View** and **Downsample** no longer hide
  points that should show. **Scale**, **Calibrate**, **Trace calcs** and **Normalize** ask you to turn the FFT or **Y
  vs. Y'** off, instead of taking frequencies for distances.
* **Export…** (right-click on a graph) writes the scaled distances that a line profile shows and the curve of
  **Compare**, and no longer the lines of **Measure**.
* **Reverse** keeps the distance scale also on images whose axes have different units, and a curve added in another
  unit stands at its own x values.
* **Loess** smoothing no longer flattens good points of a short spectrum, or of a peak beside a flat stretch, and
  gives the same curve in any unit of the counts.
* **Quantify** names the fits that did not converge, open or saved: their atomic % can be far off.
* **Stitch Spectra** says when a window was moved to agree with a neighbour whose own shift from the fixed window is
  not known.
* **XPS profile** of an image with uneven steps along x or y: the dots lie on the pixel whose energy the spectrum
  shows. The spectra were right.
* **Calibrate energy** finds the Fermi edge also while the graph shows its Fourier transform.
* **Show saved profiles** gives sums and means a graph each. An open t profile, and the legend of a saved profile's
  graph, come back with the experiment.
* **Figure page**: a line profile with a distance scale and Plot Options shows the same part of the curve as its
  window. The fill under a curve on a logarithmic axis that runs downwards is on the right side.

Fixed: files and experiments
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Import**: only files that you see in the list are loaded. Files selected in a folder that you had left or closed
  came along.
* **Autosave** also makes its recovery copy of an experiment that holds only folders and notes so far.
* **session.save()** no longer replaces what another athina saved meanwhile: it stops with an error. It also saves
  what is typed in open notebooks and notes.
* A curve over dates or with text, added by a script, kept the whole experiment from being saved. It is refused now,
  with the reason. A number of the type long double in the metadata no longer stops saving. All coordinates of a curve
  added by a script are kept.
* **Edit data**: a very small number typed into 32-bit data no longer becomes 0.
* **Elmitec files**: scans over the photon energy at one start voltage have the photon energies on the z axis.
* **HDF5 Import Profile**: units left empty are taken from the file. What athina guesses from a file has the axes of
  4D data too, and no longer mixes up x and y of square images.
* **Files joined into a stack**: every layer has the photon energy of its own file, or none if that file gives none.
* **Browse Experiment** brings the wave that you selected, also when its name has a slash.
* **4D data** with one layer in each chunk can be exported whole as TIFF again. The export says when a PDF, GIF or
  WebP file holds only the chunk shown.
* **Saved graphs** whose place is no longer on the image show the whole image and say so. A **color wheel** in a
  figure copied or exported right after a change of the colors has the new ones.

Fixed: console, scripts and command line
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* What numpy functions make of 8- and 16-bit images is a wave now. Give it to OpenCV, Pillow or a random shuffle as
  np.asarray(...).
* **Undo()** in the console takes back session.remove, session.rename and session.replace too.
* session.add and session.replace keep the axes of a wave, turn masked points into NaN, and store a copy of what they
  are given.
* Python console: after roll or reindex along z each layer keeps its name and recorded values.
* Igor mode: commands such as WaveStats and Duplicate find a wave called s, p, x or t.
* **From History** says when a step was made by a script.
* Fractions of pixels, such as binning by 1.9, are refused in the console and in scripts. They were cut down to whole
  numbers without a word.
* **Command line** (``python -m pyathina cli``): ``apply --output`` refuses a file that exists already, and ``import
  --name`` also names several files (Fe, Fe_0, Fe_1).
* **Headless alignment** (``python -m pyathina.batch_align``): ``--mode wrap`` fills the border with the right rows
  and columns. A ``--cval`` that the images cannot hold is refused.

1.70.3 — 26 December 2026
-------------------------

Corrections only, found by a long search for faults in 1.70.2.

Check these results if you have used them
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Stitch Images** of whole stacks that were scanned in opposite directions (energies up, then down): layers of different
  energies came together without a word. They are joined energy by energy now.
* **Stitch Images**, maps saved after the first piece was moved by hand, or saved without the first piece when the pieces
  are in different units: the x and y axes were wrong. Stitch such a map again from its pieces.
* **Stitch Spectra** of a window with coarse steps beside one with fine steps: the factor could be wrong by up to about 10 %
  where a sharp line lies in the overlap. A spectrum with fine steps in only a part of it could lose most points there.
* **Drift correction**: a layer could be laid several pixels wrong on a cosmic ray of more than a few pixels. In a small
  round field of view with exactly 0 around it and hot pixels, no drift was found. With **Phase** and **Cumulative**, a slow,
  steady drift was lost or exaggerated.
* **Angle map** (Fit XMLD Map) with a function you typed: some pixels came out 90° wrong where K1 is negative. The usual fit
  is as before.
* **Python console**: np.diff, np.trapezoid, np.dot, np.where and others gave wrong numbers for 8- and 16-bit images, 65436 in
  place of -100 for example.
* **Text files**: a spectrum exported by athina and loaded again could have other values, 1125 in place of 1.125, where whole
  numbers stand beside numbers with three decimals.

Fixed
~~~~~

* **Drift correction** names the layers it is not sure of with a drawn region below 48 pixels, and all layers after a step
  that it could not measure (Cumulative).
* **Peak fit** and **Fit maps** tell the right uncertainty of the areas from a Shirley (data) or Tougaard (data) background. It
  was up to four times too small.
* **Text import** says which lines were left out because a cell held no number.
* **Igor files**: signs such as ° and Å are read right in waves saved on a Mac before Igor 7. In **Browse Experiment**, the
  wave you drag is always the one that comes in. 4D data from another experiment keep the chunk shown.
* **GIF and WebP** export says when layers that look alike became one frame.
* **Stitch Spectra**: the words on the detector's sensitivity are right when ends are left out.
* **Scan list, notes and stars**: they stay with the right scan when folders are renamed, copied and begun anew while you
  type, with two athinas open on one computer, when the drive was away, and when Excel saves an old copy.
* **Macros > From History**: steps after a range of layers (isel, sel, sortby), after rolling(...).mean() and after a
  comparison are written right, and **Check** no longer stops on a dataset of whole numbers.

1.70.2 — 25 December 2026
-------------------------

Also changed
~~~~~~~~~~~~

* **Interactive XMC(L)D.** **Zero in ROI** is a button of the bar now, beside **Align**: it stays down while the blue
  rectangle is there. **Leave out dark pixels** stands behind the 1:1 and tight buttons.

1.70.1 — 25 December 2026
-------------------------

Corrections only, found by a search for faults after 1.70.0.

Fixed
~~~~~

* **Scan list.** A quotation mark typed by hand into ScanNotes.csv no longer cuts the notes of several lines on other scans.
* **Scan list.** When somebody with athina 1.63 to 1.66 changed the note of a folder that is a scan (or of a scan named with {name}), the note and its star no longer leave the scan: athina takes the changed text back for it.
* **Scan list.** Typing with no row selected could select a row by itself and save the words after the first blank as that scan's note; now nothing happens until a row is selected.
* **Scan list.** A double-click with Cmd (Ctrl) held on one of several selected scans imported the other scans instead of the one double-clicked.
* **Scan list.** The command search and the scan notes window no longer ask for a place beyond the screen when the Data Browser is narrow and at the left edge.
* **Scan list.** Preferences and the Guide of the Scan List tab no longer ask for a place beyond the screen when the window they belong to is narrow and at the left edge.
* **Notebooks.** On the finished page and in the PDF of a notebook, a line with an emoji lost a letter at its end for each emoji, and a picture below it could be missing.
* **Notebooks.** A line with nothing but a backslash put an empty box on the finished page of a notebook and ran the following lines together.
* **Notebooks.** After a line with ```code``` closed on the same line, all later lines of a notebook ran together on the page and in the PDF, a picture without caption was missing, and the exported Markdown file did not find its pictures.
* **Notebooks.** A picture copied from the finished page of a notebook lost its width when pasted, and a caption such as 5*3*2 became 532.
* **Notebooks.** In a plain-text notebook, a line indented with spaces or a tab lost its indent on the page and in the PDF when it followed a picture.
* **Notebooks.** A notebook whose text began with the invisible mark of a Windows text file (or had it right after a picture) counted as changed as soon as it was opened; with the reversed mark its text was shown as wrong letters.
* **Notebooks.** The PDF of a notebook left out emoji without a word; they are in the file now, also in the title below each page.
* **Notebooks.** After adding a picture in the middle of a line that had an emoji before it, the cursor could stand behind the rest of the line instead of before it.
* **Magnetization map.** A ticked layer without any values, or two layers that never show the same part of the image, switched the check of the layers off ("no check: three layers always fit"), so a wrong direction or a weak layer was not told and the map was saved without a question.
* **Magnetization map.** A series with the light turned in steps of 5° or less was refused with "Three different directions of the light at least are needed", however many directions it had.
* **Scan list.** A note can begin with a sign that needs Option or AltGr, [ or @ on many keyboards. Such a key did nothing.
* **Magnetization map.** Directions that cover the circle badly are told as "300° to 30° only". It said "300° to 390°".
* **Magnetization map.** The first answer counts every layer that is used as a direction. It left out those within 5° of
  another one, so 37 layers in steps of 5° were "19 directions".

1.70.0 — 25 December 2026
-------------------------

athina has **stable** versions now, and this is the first one: until the next one, 1.70.1, 1.70.2 and
so on bring corrections only. New features come first in experimental versions, for those who choose
them (:ref:`stable or experimental <stable-experimental>`).

New
~~~

* **Scan List: a star for the good scans.** Click the star before a scan, or press ⌘E (Ctrl+E) for all
  selected rows: the row turns yellow. The stars are saved like your notes, in the column "Marked" of
  ``ScanNotes.csv`` in the data folder, so your colleagues see them, and Excel can read and write them.
  An older athina leaves them as they are. See :ref:`the notes and stars <scan-stars>`.
* **Scan List: Show.** All scans, only those with a note, or only those with a star. The line below the
  list says how many rows are hidden.
* **Scan List: the spectrum grows while you measure.** Draw a rectangle on the image: the curve below it is
  the mean of the measured pixels in it for each image of the scan, and new points come with the new
  images. An image that cannot be read is a gap. See :ref:`scan-curve`.
* **Scan List: a summary of the beamtime.** **Export ▾** writes the rows that are shown, or the selected
  ones, as a PDF to print (a small picture, the facts and the whole note of each scan) or as a table for
  Excel. See :ref:`scan-export`.
* **The scan list reads your file names.** It knew only the names of the beamline MAXPEEM. Now **Preferences > Scan
  List** has a table where you say what your files are called: ``{name}_{number}`` for Co_scan12_0001.tif, for example,
  or ``run{scan} image {number}``. ``*`` stands for any text and ``?`` for one character. **Guide** explains the
  words and has examples to click, and **Try it** shows at once what athina reads in the name of a file of yours. The
  names of MAXPEEM are there from the start, and with them nothing changes (:ref:`scan-names`).
* **A folder can be a scan.** A folder with a series of images, scan101.dat, scan102.dat and so on, is one row now,
  and its name is the ScanID. The names differ only in one number and fit no line of the table, and there are no other
  folders in it. Other images beside them keep a row of their own. A tick in the same tab turns this off
  (:ref:`scan-folders`).
* **Look for new scans every** is in the new tab, too. It was in **Preferences > Workspace**.
* **Notes stay with their scans** when you change these settings, and when Excel makes 12 of the ScanID 0012. A note whose
  image is part of a scan now is told below the list, and comes back when you change the settings back.
* **Stable or experimental updates.** **Preferences** has a new tab **General**, where you choose which versions
  athina offers: stable ones, as before, or experimental ones, too, which have the newest features first
  (:ref:`stable or experimental <stable-experimental>`). **Check for updates when athina starts** is there now.

1.66.0 — 24 December 2026
-------------------------

New
~~~

* **Pictures where you write.** **Write** in a notebook now shows each picture in its place in the text, with its
  caption, also when **Markdown** is not ticked. A picture is like a letter: select it, remove it, copy it, and Undo
  brings it back. The text of your notebooks stays the same.
* **Caption and width of a picture.** Double-click a picture under **Write**, or right-click it and choose **Caption and
  Width…**. The width is in % of the page; leave it empty for the picture's own size.
* **Show Pictures as Text.** Right-click the text of a notebook and tick this to see the lines of the pictures as
  before, for example ``![Picture 1](picture-1.png)``. It counts for all notebooks.
* **Times of a notebook.** The foot of its window shows when it was created and changed on your own clock, for example
  "Created 24 December 2026, 20:36".
* **Overlay: two images on each other** (**View > Overlay**, and a button in the Explore tab).
  Fade from one to the other with a slider, drag a line between them, let them blink, or see
  their difference in blue, white and red. In red and cyan, what the two have in common is
  gray. Images with other pixel sizes, or in nm and µm, lie where their axes say.
* **Move one image onto the other** in the same window: by numbers, with Shift and the mouse,
  or with Alt and the arrow keys. **Align** measures the shift, also when bright and dark are
  exchanged; when no shift is sure, nothing moves and the window says so. **Save Moved** keeps
  the moved image, or the whole stack, as a new dataset.
* **Stitch Spectra.** An image of the dispersive plane shows only some eV at a time. Measure
  several start voltages with overlapping energies, and athina makes one wide spectrum of
  them. For a stack, **Stitch Layers…** in the XPS profile window takes its line and energy
  scale on every layer. For saved spectra, select them, then **Analysis > Spectra > Stitch
  Spectra…**. The windows are matched together, by a factor, an offset or both. A table shows
  the numbers with their errors, a graph the differences in the overlaps, and a sentence says
  whether the overlaps agree.
* In **Stitch Spectra** you can leave out the edges of the detector, correct small energy
  shifts where a line shows them, and correct the detector's sensitivity along the line.
* **Stitch Images** (View > Stitch Images, and in the Explore tab) joins images of neighbouring
  regions into one large map. Select the images, or one stack whose layers are the pieces.
  **Place All** finds the places from what the overlaps show, best 15 % of an image or more, and names in
  orange the pieces that match no other one (:ref:`stitch-images`).
* **Move each piece by hand** where that fails: drag it, use the arrow keys or type its place. The
  selected piece is half transparent. **Snap This** finds its best place nearby, **Pin** keeps a
  piece where it is, and Undo and Redo take it all back and forth.
* **Overlaps in Stitch Images**: a soft blend, a sharp seam that keeps the measured values, or
  the mean; one factor for each piece makes them equally bright. Maps around zero (XMCD) and maps of
  angles take no factor. The window says how well the overlaps agree, in pixels, and warns when
  uneven light makes the factors wrong.
* **Same places for** another set: the images of the other helicity, or every layer of the pieces, are
  stitched with exactly the same places. They take the same factors unless you choose otherwise,
  so an XMCD image of the two maps keeps the values of the pieces. The window says when the light of
  the two sets differs from piece to piece, and how large the steps in an XMCD image would be.
* **Stitch** in the console makes the same map again; **Macros > From History** writes it.

Also changed
~~~~~~~~~~~~

* **Magnetism > Magnetization Map… takes one stack of finished XMCD images** in place of the two
  stacks of the helicities. You calculate the XMCD of each direction of the light, turn the images
  back when the sample was turned, lay them on each other and put them into a stack, as you do for
  an XMLD map. athina no longer turns, flips or shifts the images, and no longer looks for the
  azimuths or the zero. You give the direction in which the light goes on each image, by first
  direction and step, as a list or in the table, and its angle above the surface. How to prepare the
  stack is in the manual (:ref:`magnetization-map`).
* **The magnetization map is faster and shorter to use.** Every change of a setting makes the map anew
  at once, also for large images. The table shows how well each layer fits the others, so a layer with
  the two helicities exchanged stands out. Three answers say whether the directions suffice, whether the
  fit describes the images, and how well the direction is known.
* **Scripts and macros that call** ``MagnetizationMap`` **must change**: it now takes the XMCD stack and the
  directions of the light, ``MagnetizationMap(Co_xmcd, [0, 72, 144, 216, 288], grazing=16)``. The
  arguments ``light``, ``zero``, ``fov_rotation``, ``flip_y``, ``exchange`` and ``by_hand`` are gone,
  and ``azimuths`` is now ``directions``. Directions count on the image as you see it, and no longer
  in the lab.
* **Maps saved by athina 1.63.0 to 1.65.0** stay as they are, with their history. Their window does not
  open again.
* The example experiment has a finished XMCD stack, ``Co_xmcd``, for the magnetization map.
* **Preferences > Workspace** has a section **Folder Monitoring** for how often the scan list
  looks for new scans.
* Pasted pictures are kept in the usual colors (sRGB). A screenshot carried the color profile of
  your display, so its colors were others on another computer, and messages came in the terminal.

Fixed
~~~~~

* **The same picture twice, side by side.** **Read** and the PDF file showed only one of them.
* **Opening is no change.** An experiment no longer counts as changed when you only open a notebook whose text has
  line ends or spaces from another program.
* **A crash** was possible when you opened another experiment shortly after a notebook was seen
  under **Read**.

1.65.0 — 24 December 2026
-------------------------

New
~~~

* **Notebooks** (Utilities > Notebooks) are now a lab book with pictures. Type under **Write**, in
  Markdown: headings, lists, tables, bold, code, links. **Read** shows the finished page. Untick
  **Markdown** for a notebook of plain text, which stays exactly as typed; your notebooks of
  older versions are plain text at first (:ref:`notebooks`).
* **Pictures in notebooks**: copy a graph or an image in athina, or take a screenshot, and paste
  it. Or drop PNG, JPEG or TIFF files, or choose them with **Add Picture…**. They are saved in
  the experiment. athina 1.63 and older show the text only, but keep the pictures when they save
  the experiment.
* **Export** in the notebook's window writes a PDF (A4, with page numbers and text you can
  select) or a Markdown file with its pictures in a folder beside it.
* **Guide** in the notebook's window shows what to type for headings, lists, tables and
  pictures, and what you get. A click puts the example at the cursor.
* The example experiment opens its notebook under **Read**.

Corrected
~~~~~~~~~

* **Figures exported as PDF**: the text of some could not be searched or copied, when one font
  had nine different letters on the page.

1.64.0 — 24 December 2026
-------------------------

New
~~~

* **XMC(L)D** and **Normalise By Image**: **Leave out dark pixels** empties the places
  without light, where the ratio is only noise. The tick is in Interactive XMC(L)D, in the
  window that asks for w1 and w2, and in the Operations Panel for the commands that have no
  window. Off at the start. In the console: ``XMCD(a, b, leave_out=5)`` and
  ``Normalise(w, by, leave_out=5)``.
* **Segment**: a mode for images with only + and − domains, nothing neutral: **Two kinds
  +/-, nothing neutral**. The first mode is now called **Signed +/-, with a neutral
  area**; it calculates as before.
* **Fit XMLD Map** saves one more map, the **significance of the wave** in %. 99 % means
  that noise alone makes so strong a wave in 1 of 100 pixels. Take it under **Only where**
  in the angle histogram, and the pixels that show only noise are left out. Untick it in
  the dialog for the five maps as before (:ref:`xmld-maps`).
* **Fit XMLD Map** can divide each layer by its mean in a **reference region**, for light
  that changed from image to image: a decay of 5 % looks like an XMLD of 1.8 % in every
  pixel. Draw a rectangle where there is light but no magnetic signal, never inside a
  domain. Off at the start (:ref:`xmld-reference-region`).
* **Only where** in the angle histogram lists the other maps of the same XMLD fit first,
  and by what they are, such as "XMLD amplitude".
* **XMCD Sum Rules on a sloping background**: tick **Subtract a line through the
  pre-edge** and drag the blue region. It works for the moment maps, too, and needs a
  scan that starts 12 eV or more before the edge (:ref:`pre-edge-line`).
* **Moment maps with less noise**: match w2 once for the whole image, when the light is
  even. The message at the end says when it is not (:ref:`moment-maps`).
* **Normalize: edge step = 1** in Peak fitting can take a flat pre-edge level, for scans
  that start only a few eV before the edge (:ref:`peak_fitting`).
* **Shirley (data) and Tougaard (data) in Peak fitting** have **Edge average**, as
  **Background…** has: more points at the ends for noisy spectra.
* **Reference fit** of optical densities can save a map of the standard error of each
  amount: **Error maps**, off at the start (:ref:`stxm-reference-fit`).

Other numbers than before
~~~~~~~~~~~~~~~~~~~~~~~~~

* **Peak fitting: larger ± for strong lines.** From 40 points on, the ± take the noise as
  it is at each point. For a strong line in counts the ± of position and height are about
  twice as large as before, which is what repeated measurements give. The fitted values
  are the same, and a saved fit keeps the old ± beside the new one. The ± of a
  **Fermi edge** in **Calibrate** is found in the same way.
* **Spectral PCA** suggests as many components as show structure in their eigenimages: in
  short series often 2 or 3 instead of 1, so that a reconstruction keeps an XMCD of a few
  per cent. Results made with the suggested number can differ from earlier ones. The number
  of the scree stands in the line at the bottom: type it to have them as before
  (:doc:`how_to_spectral_pca`).

Also changed
~~~~~~~~~~~~

* **Drift correction on Windows and Linux** took about six times longer than needed, and with
  other programs at work much more: 42 s instead of 7 s for 20 images of 512 pixels. The
  results are the same. The Mac was not affected.
* **Flatten** and **Background** of a stack show their progress and can be cancelled.
  (athina did not answer until all layers were done.) A large array in Flatten takes less
  time, with the same numbers.
* **Peak fitting, Normalize**: a drag of the blue or the green region moves that region.
  (It moved the whole fit range.)
* **Run fit**, **Fit all** and **Fit maps** in Peak fitting take a number that was typed
  without Return. (The fit was made with the one before.)
* In small windows no line is cut off or lies over another in **Moment maps**, **Fit XMLD
  Map**, **Spectral PCA** and **Reference fit**.

1.63.0 — 24 December 2026
-------------------------

New
~~~

* **A scan list for the beamline.** **File > Scan List…** shows the scans in your data
  folder and all folders in it, and which one is running. It looks for new files by
  itself, every 30 s. Click a scan to see its images, type a note on it, and
  **Import as Stack** makes one dataset of it, with your note. The notes are a table in
  that folder, which Excel opens. Your macros can take the files of a scan, too
  (:ref:`scan-list`).
* **Magnetism > Magnetization Map…** gives the direction and the size of the magnetization in
  every pixel, from the images of both helicities at three or more azimuths of the sample, taken
  with light at a small angle to the surface. athina lays the images on each other, finds their
  azimuths by itself, and answers four questions: do the images lie on each other, do the
  azimuths agree, does the fit describe them, how well is the direction known. What is doubtful
  is orange, with a way to put it right. The maps come with their errors, with the images they
  are made of, and with all of this in their history. A macro from the raw files to the two
  stacks is in the manual (:ref:`magnetization-map`), and the example experiment has a series to
  try it with. So far it was tried on made-up images only: check a map for a paper against a
  domain whose direction you know. In the console: ``MakeStack`` and ``MagnetizationMap``.
* **Maps of a direction** that goes round in 360°, as the angle map of the magnetization, open in
  colors that go round with it. The color wheel, the arrows and the angle histogram start right
  for them, and wheel and arrows follow when the map is turned or flipped.
* **Macros: your own functions as commands.** A few lines of Python do a whole chain:
  load a stack, correct its drift, and keep only the average. athina makes the window
  that asks for the function's arguments, and runs it for as many files or datasets as
  you choose, files also in pairs. A drift that looks too large is not applied: that file
  is listed at the end. **Macros > My Macros…** has an editor and four examples, one of
  them from raw files to XMCD (:ref:`macros`).
* **athina writes the macro for you.** Do the steps once with the menus and panels, then
  choose **Macros > From History…**. **Check** runs the macro and compares its result
  with your dataset, value by value (:ref:`macro-from-history`).
* **A page with panels (a), (b), (c) for a paper.** **View > New Figure** makes it from
  the open images and graphs, at the width and with the text size of the journal you
  choose. Each panel follows its window: change the colors or the zoom there, and the
  page has it. Export it as PDF, SVG, TIFF or PNG at the exact size
  (:ref:`figure-page`).
* **Zero in ROI** in **Interactive XMC(L)D…**: drag a blue rectangle to a place without
  magnetic signal, and the factor makes the result zero there, also while you shift or
  warp w2. That makes up for a different photon flux of the two images. athina gives the
  error of the factor and of the zero (:doc:`how_to_xmcd_domains`). In the console:
  ``XMCD(a, b, zero=(x, y, width, height))``.
* **UserData**, a folder at the top of the Data Browser, holds what you write yourself:
  notebooks, figure pages and a copy of your scan notes. It is removed only by typing
  its name, and never by a command or a macro (:ref:`user-data`).
* **More commands in the console**, which calculate as the buttons do: ``Load``,
  ``Scale``, ``Drift``, ``ApplyDrift``, ``Shift``, ``Warp``, ``Normalise``, ``Flatten``,
  ``Background``, ``RotateImage``, ``Repeat``, ``XMCD``, ``Formula``, ``Spectrum``,
  ``Run``, ``Keep`` and ``Export``. In one line:
  ``avg = Average(Drift(Load("w034.h5")))``. ``Drift(minus, reference=plus)`` lays one
  image onto another, also when domains are bright in one and dark in the other
  (:doc:`console_guide`).

Other numbers than before
~~~~~~~~~~~~~~~~~~~~~~~~~

These gave a wrong result, or a worse one. Where one of them applies to you, do the step
again.

* **Drift correction of raw images with weak contrast** (a few per cent) found no drift, or
  one some pixels too small, and said "finished". The uneven light and the pattern of the
  camera's pixels stand still, and matched better than the sample. All methods now
  measure the sample alone, also in a round field of view and where the contrast turns
  round. **Correct raw series of weak contrast again**, from the raw images, and series
  with only broad, soft structures; clear images with sharp ones were right, and change by
  some hundredths of a pixel (:doc:`how_to_operations`).
* **Drift correction** was led astray by single hot or dead pixels, rows and columns of the
  camera, by cosmic rays, by a round field of view over dark counts, and by stripe
  domains. Correct such series again, too.
* **Feature** drift correction could throw single layers by up to hundreds of pixels: it
  used matches that did not agree with each other. Now they have to.
* **Threshold, Segment and Particle Analysis of an image with a few hot pixels.** One
  pixel of 65535 was enough: **Otsu** could take a wrong half of the image, **Yen** none
  of it, and **Triangle** went wrong, too. Such pixels are left out of the scale now, and
  the message gives their number. Other images give the threshold they gave.
* **Peak fitting, Normalize: edge step = 1**, on a short scan. The pre-edge region reached
  into the edge, and the step came out too small (Mn L₂,₃ from 635 to 660 eV: 0.39
  instead of 1, now 0.8). The region ends before the edge now.
* **Fit maps.** A position that ran to the end of its ± window stood in the map like a
  measured one; it is left empty. One hot pixel no longer decides which pixels **Leave
  out** drops.
* **Auto Drift with All chunks** (4D data) measured every chunk in the regions of the chunk
  that is shown. Where another chunk had no feature there, its drift was wrong. Each chunk
  has regions of its own now.
* **Extract chunk** (4D data) gave the new stack the saved drift corrections of another
  chunk, and **Apply Saved** moved other stacks by them.
* **Slice viewer** and **FFT filter**: an area or shape dragged with Option (Alt) was
  turned on the screen, but the mean or the mask was still that of the unturned one. They
  no longer turn.
* **Interactive XMC(L)D** with a warped w2: the arrow keys moved it along the direction of
  the warp. They move it as you see it.
* **Export graphics** as PNG, TIFF or JPEG, of an image with more pixels than the picture
  has: some were left out, and fine lines came out as broad stripes that are not in the
  data. Each pixel of the picture is now the mean of those it covers.

A word where a result means less than it seems
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The calculations are the same. The message, the window or the dialog says it now, and the
manual says what helps.

* **Drift correction** says so when it cannot trust a shift: it names the layers that it
  could not measure, and those that may be more than a pixel off.
* **XMC(L)D**: how many pixels are beyond ±1. In a dark surround the result is anything, up
  to millions, and spoils the contrast and every mean. **Stats** in **Interactive
  XMC(L)D** also gives the XMCD of the mean values, which is right with few counts, where
  the mean of the pixels is not. **Random sample** says when some layers are in both
  averages: the result is quieter than the real noise.
* **Centre Histogram** puts the most frequent value at zero. The manual promised that this
  is zero XMCD, which is wrong with unequal domains. The message says when the histogram
  has two peaks.
* **Segment**: the threshold and the share of each class. **Signed** calls a third or more
  of an image neutral when it has only + and − domains; the manual says which choice is
  for which image.
* **Particle Analysis**: when the particles hardly stand out from the noise. Plain noise
  gives hundreds of them.
* **Normalise By Image**: where the image it divides by is almost 0 or negative.
  **Background** and **Flatten**: when a large dark border bends the background. The
  **Flatten** dialog says up to which size details stay: with the array of 15, domains go.
  **Resampling** to less than half the size: that it takes single points, while
  **Binning** averages all pixels.
* **ROI stats**: **V_sem** is marked "for independent pixels", which those of a camera are
  not.
* **Fit XMLD Map**: when all pixels share a wave (light that changed from image to image
  looks like XMLD), when half of them show no more than noise, and, in the dialog, when
  the light's angles leave out so much of 180° that noise prefers some directions.
  **Inspect XMLD Fit** gives the errors of K0, K1 and K2.
* **XMCD Sum Rules**: when a falling background turns the edge step round, so that the
  moments mean nothing, when the step is lost in its noise, and when the spectra look
  smoothed. The moment maps count the pixels with a step turned round. The ± is named for
  what it is: point-to-point noise, without slow changes of the light.
* **Peak fitting**: when a Shirley or Tougaard background taken from the data did not
  converge, or how uncertain the noise at its ends makes the areas (on a weak line several
  times too large); and when the ± are too small, for smoothed data and for strong lines
  in counts. The edge step has its error, and the window says when a normalized spectrum
  comes out upside down or ends below 0. **Fit maps** counts the pixels with such a
  background, and those whose position or width ran to its limit.
* **Curvature** of a band map: when one hot pixel sets ``C₀``, and which.
* **Calculate OD**: when many pixels hold fewer than 25 counts, where the mean OD comes out
  too high. The **Reference fit** page says how to read the residual, and what **Not
  negative** does to an empty area.
* **RGB Composite, overlap classes**: when a map does not fall into two groups. Otsu's
  threshold also splits noise, and the table showed the element on half of the area.
* **Spectral PCA**: which components are left out although their eigenimage shows
  structure. A reconstruction could lose a real XMCD of 3 % at "Captured: 99.5 %".
* **Plot z-profile** with **Summed ROI intensity**: when pixels without a value are missing
  from the sum on some layers more than on others.

Also changed
~~~~~~~~~~~~

* **The history says more of a second image.** An XMCD, a formula, a normalised or
  drift-corrected stack keeps what had been done to the other dataset (w2, the flat field,
  the stack whose drift was applied) until then, also when you change or remove that
  dataset later. A saved z profile keeps the steps of its stack.
* A command of the console that takes long, such as ``Smooth`` of a large stack, shows a
  window with **Cancel**. (athina stood still until it was done.)
* **A mask, edges, an FFT, a second derivative or a curvature** is named for what it is.
  (It kept the name of the values it was made from, such as "optical density".)
* A graph that shows the phase or another part of a complex curve has the title of that part
  on its axis.
* **Browse…**: a whole experiment that is copied brings its notebooks along, the note of its
  top folder, and its figures and saved graphs. (Notebooks and note stayed behind without a
  word.)
* An experiment with many windows is not marked as changed as soon as it is open. (athina
  asked to save it.)
* A double-click on a folder of the Data Browser that holds something opens and closes it.
  (Nothing happened.)
* ``Undo()`` in the console names the new dataset that it takes back. (It said "changes".)
* **Load ID…** did not find files whose name ends with the ID, such as ``scan-0123.h5``.
* **The curves of a graph keep their look** when an experiment is opened again: colors,
  line styles, and those hidden in the legend. (A color given to the first curve was lost.)

1.62.0 — 23 December 2026
-------------------------

New
~~~

* **⌘K finds commands by what they are called elsewhere.** Type what you want to do:
  "flat field" finds **Normalise By Image**, "crop" finds **Partition**, "spectrum"
  finds **Plot z-profile**. Every entry of the menus is there, with its place and its
  key. A greyed command says what it needs, a slip of the keyboard is put right, and
  the last row looks your words up in the manual (:ref:`command-search`).
* **File > Open Example Experiment** makes a small experiment to learn athina with:
  raw images for an XMCD image, sum rules, an XMLD map, a core level, an STXM stack
  and a band map. The right answers are known, and a notebook gives the steps
  (:ref:`first-steps`).

Changed
~~~~~~~

* The **Command Palette** is called **Search Commands…** in the menus. ↑ and ↓ move
  the choice while you type. A command that changes the data at once, such as **Flip
  Stack**, takes a second ↵.
* **Save Experiment As…** offers a new experiment a name that no file in the folder
  has. (It offered ``experiment.h5``, which could be another experiment of yours.)

Fixed
~~~~~

* Entries of **Utilities > Commands > Favorites** and **Recent** stayed grey, or stayed
  active, as they were when the menu was made.

1.61.0 — 23 December 2026
-------------------------

New
~~~

* **ls, ll, cd, pwd, mkdir, rmdir, mv, cp and rm in the console** work on the data
  folders and datasets of the experiment, typed as in a shell: ``mkdir raw``,
  ``mv w1 raw``, ``cd raw``, ``rm tmp*``. ``Undo()`` takes back what they change, and
  nothing is written over. Tab completes the folders, and the text above the
  console helps. With ``!`` or ``%`` in front a command is about the disk
  (:ref:`console-folders`).
* In IPython the prompt shows the data folder you are in: ``root:raw In [3]:``.
* **Deleting files on the disk asks first.** When ``!rm``, or an ``rm`` in a
  ``%%bash`` cell, is about to delete something, it waits, and athina shows which
  files and folders. You can move them to the Trash instead. Your home folder and
  whole disks are refused (:ref:`ipython-console`).

Changed
~~~~~~~

* In the IPython console ``mkdir raw``, ``ls``, ``cd raw`` and ``pwd`` were about the
  disk. They are about the experiment now; for the disk there are ``!mkdir raw``,
  ``!ls``, ``%cd raw`` and ``%pwd``.

Fixed
~~~~~

* A dataset renamed in the console (``Rename()``, ``Rename`` and ``MoveWave`` in the
  Igor Pro emulation) kept its old name on the image a saved profile was taken
  from, and in the title of **Edit data**.
* In the IPython console **Tab** found nothing in a line that begins with a dataset
  called ``cp``, such as ``cp - np.me``.
* A command of the shell inside an ``except:`` block printed its output twice.
* ``Undo()`` stopped halfway when another dataset had taken a name meanwhile. It
  goes on, gives the dataset a number, and says so.

1.60.0 — 23 December 2026
-------------------------

New
~~~

* **On a Mac the Data Browser closes like any other window.** Its red button
  and **⌘W** only hide it: your images, graphs and the experiment stay open,
  and athina asks nothing. (The red button ended athina, with every window; **⌘W**
  did nothing there.) **Window > Data Browser** (**⌘B**) opens it again from any
  window of athina, and brings it to the front when other windows cover it; so
  does a click on athina in the Dock when none of its windows is open. **⌘Q** ends
  athina, with its questions as before (:ref:`close-data-browser`).

  While it is closed, commands for the selected dataset (**Data > Change
  Scaling…**, **File > Export**) are for the image or saved profile in front, and
  what the status bar says shows for a few seconds over that window. On Windows and
  Linux, whose menus are part of the Data Browser, closing it still ends athina;
  **Ctrl+B** brings it to the front.

* **IPython in the console** (``pip install "pyathina[ipython]"``). The Python
  mode is IPython's own console then, on your datasets: several lines in a cell,
  ``In`` and ``Out``, ``%timeit``, ``%run``, ``w1?``, plots of matplotlib in the
  console, and commands of the shell (``!mkdir results``, ``files = !ls``). As
  before, an array you name becomes a dataset and ``Undo()`` takes back a cell. A
  shell command that takes longer has a **Cancel**. Without IPython the console
  is as it was. The standalone app brings IPython along in downloads of 1.60.0 or
  later; its updates alone do not add it (:ref:`ipython-console`).
* **Tab** completes on the console's command line, in Python and in the Igor Pro
  emulation: waves, commands, functions, data folders, files after ``!``. Tab
  again goes through the suggestions in a circle, Shift+Tab back.
* **The text above the console helps with the command you are typing**: what
  ``Smooth(``, ``np.percentile(`` or ``Make/`` take, and what they do; the size
  and axes of a wave.
* **Waves do what numpy arrays do** in the Python console: ``reshape``,
  ``flatten``, ``sort``, ``take`` and 21 more methods were missing, and with
  them functions such as scikit-image's ``threshold_otsu(w1)``.
* In a notebook on athina's Jupyter kernel the datasets are there by name
  (``w1.mean()``), as copies. What it assigns or changes stays its own.

Changed
~~~~~~~

* ``w1.cumsum()`` and ``w1.cumprod()`` (and ``np.cumsum(w1)``) without an axis go
  through all points in a row, as in numpy. They added up along every axis.

Fixed
~~~~~

* **Export…** in a graph's right-click menu: closing the graph left its Export
  window open, and **Close** there failed every time ("wrapped C/C++ object of type
  QGraphicsRectItem has been deleted"). It closes with its graph now, as do the
  file dialog after it and the color dialog of a color scale.
* **The numbers in the files of that window.** **CSV** wrote very small ones as 0
  (a current of 1.2e-12 A became 0.0000000000); the second file written from one
  window had no x column; and with one x for all plots, curves with other x values
  stood beside those of the first. **HDF5** held what was drawn, the logarithm on
  log axes and only some points of a long curve, not the data. Files with small
  numbers that were written this way should be made again.
* The same window could not save a graph as **SVG** at all, and replaced a file
  without a question when its ending had not been typed. What goes wrong there is
  said in a plain message now.
* A graph copied while its Export window was open had that window's yellow frame.
* **Plot Options** in a graph's right-click menu (Power Spectrum, Downsample, Clip
  to View, Alpha, Average) stopped with an error in the windows for sum rules, FFT
  filter and particle analysis.
* A profile's graph on a **log axis** was stored in an experiment with the logarithm
  of its range, and showed another part of the curve when it was opened. Calibrate
  and the read-out under the mouse in Peak fitting took the logarithm too.
* ``Undo()`` in the console after ``session.apply`` or ``session.add`` takes back the
  dataset they made. It took back the command before them, and what that had made
  or changed was lost.
* The table of a set of spectra, a series of roses and the **Style** of a live
  profile stayed open when the window they belong to was closed.
* Sum rules over a saved area that was drawn on w2: after both stacks had been
  cut or binned, and w1 has another scale than w2, no pixel was found, or a
  wrong one was averaged without a word.
* A saved line profile keeps the photon energy recorded for its image. After
  **Change Scaling** had moved the layers of the stack by whole steps, Peak
  fitting and Quantify took that of the image next to it (660 eV for 670).
* **Restore from backup** takes the saved areas and lines of an image back to its
  old scale also when another step (a drift correction) had followed **Change
  Scaling** or ``SetScale`` in the console: they kept the numbers of the new one.
  An area that an older athina (until 1.42.4) had not taken along stays where it
  was drawn.
* Baselines: a polynomial of order 30 was off by rounding, by up to 0.002 at 475 on
  some computers. It is right now, as the Chebyshev one of the same order.
* A long message over an image or a graph window (**Export**) goes on in a
  second line instead of being shortened.

1.51.2 — 23 December 2026
-------------------------

Changed
~~~~~~~

* **Warp** in the interactive XMC(L)D: **Reference** is in the warp window
  now. The window remembers where you set the reference of each w1 and starts
  there, **Restore** in it starts afresh, and **Apply Warping** keeps the warp
  shown in the preview; closed without it, w2 stays as it was. (Opening Warp
  again took an earlier warp away.)

Fixed
~~~~~

Found by working whole experiments through, from files with a known answer to
the figure, and by calculating numbers that no test had checked. Each fix was
reviewed by someone who had not written it, and the corrections were reviewed
again.

XPS, peak fitting and baselines:

* In an XPS profile of files loaded as one stack (**Load as stack**, **Load
  files by name**, **Load ID…**, a folder), STV and hv were those of the last
  file for every layer. Each layer has those of its own file now, also in
  stacks of experiments saved before, and keeps them when layers are removed,
  extracted, averaged or binned. Recorded energies in keV are converted.
* Over a stack scanned in photon energy, the hv of an XPS profile follows the
  layer shown, as STV does.
* The photon energy recorded in a DAT file is kept: XPS profiles open with it,
  layer by layer, and Quantify takes its cross sections there.
* Peak fitting and Quantify take the photon energy recorded for the image a
  profile was taken from; in a stack over photon energies it was that of the
  first image.
* Calibrate energy finds the Fermi edge on an axis that is only called "Energy
  (eV)" or "E − E_F (eV)": it looked for the edge the wrong way round there,
  and took the flank of a band for it.
* In a set, a spectrum on kinetic energies among others on binding energies is
  on its own axis, and Fit all with this model leaves it out and says so.
* Fit maps no longer offers a stack on binding energies for a fit on kinetic
  energies, nor the other way round.
* Fit maps fits the right energies when the stack was flipped while its fit
  window was open.
* The line under an XPS profile gives the places of its line in the unit of
  the image (it said eV).
* Baseline > Manual: gauss, lor, sin and sigmoid are drawn and fitted right on
  axes in m or s (a line profile of a few µm in m).

Dichroism and magnetism:

* Find inflection points, Find points of the sum rules and E0 of the XAS
  normalization are right for unevenly spaced energies, such as those read
  back from the beamline: the edge was found up to 1 eV beside its place.
* Sum rules of a set of areas drawn on w2: after w1 was given another scale
  than w2, the areas were averaged at another place.
* Moment maps of stacks with an energy that has no values (I₀ was 0 there,
  say) came out empty in every pixel; that energy is left out now, as in the
  sum rules of an area, and the status bar says so.
* XMCD sum rules and moment maps take one helicity in eV and the other in keV
  (or meV); they said that the two overlap on fewer than eight energies.
* On an XMLD angle map that the fit's constraints keep in another range than
  −90° to 90° (0° to 180°, say), a new color wheel starts with that range. It
  started with −90 and 90, and gave the directions beyond a wrong color.
* The wedges of the angle histogram have the color that their angle has on the
  image, whatever the levels. Without a color wheel, and with other levels
  than exactly one period, most wedges of an XMLD angle map had the color of
  another angle; the counts were right.
* The arrow map draws the arrows of an XMLD fit made with the constraint K1 <=
  0. Its amplitudes are negative, and every arrow was left out.
* With a fit function of your own whose K2 is not the light's angle, Fit XMLD
  Map no longer promises that the color wheel and the arrows start turned; it
  says where 0° of the lab is on the image. So do the wheel's dialog and the
  arrow map when athina cannot tell what K2 is.
* The color wheel's dialog and the arrow map also warn on a phase map of an
  XMLD fit whose weak pixels were masked (Calculate…), or on a stack of such
  maps, that its values need not be directions.

Field loops:

* Hysteresis loops: a formula of two loops, such as ``(w1 - w2)/(w1 + w2)``,
  mixed their two branches when the fields were read back and differed a
  little, and Loess smoothed a loop into one line without hysteresis. Loops
  over the same fields are now taken point by point, and the branches stay
  apart; a loop over other fields is refused.
* In the z profile of a field loop, dragging the dashed line only showed the
  layers of the first half, and jumped between the two halves when the fields
  were read back. It follows the loop now; so it does in t profiles.

Band maps, reciprocal space and the Slice viewer:

* Second Derivative and Curvature on an axis with uneven steps (energies finer
  at an edge or near the Fermi level) no longer draw false lines where the
  steps change.
* Convert Angles to k takes the kind of energies from the name of the energy
  axis (Kinetic energy, Binding energy, E − E_F) instead of the one used last,
  which read a map as binding energies that had none.
* Convert Angles to k: in a scan over the photon energy the axis called
  "Photon energy" (or hv) is no longer taken for the electrons' energies.
* A scale bar drawn on a map against angles no longer comes along to its k
  map, where 5° became 5 1/Å, a bar longer than the map.
* One over a distance in 1/Å is named in Å: Measure's Reciprocal space, its
  marks, and the axes of the FFT of a pattern in 1/Å, which read "4 1/Å⁻¹" and
  "1/1/Å".
* A path or area drawn in the Slice viewer, and the names of its points, stay
  when only the stack's energies change (Calibrate energy, a new scale of the
  layers, layers removed).

Images, stacks and particles:

* **Copy** and **Export** of an image window left empty bands beside an image
  with **1:1** and **Tight** on: their message opened a status bar in the
  window, which took its height from the image. It floats over the window now,
  in profile and other graph windows too.
* Particle analysis with a rolling ball found many false particles beside the
  empty edges of a drift-corrected or turned image, or beside dead pixels,
  when the light was uneven.
* Particle analysis cut round particles into pieces on images whose pixels are
  not square (another step along x than along y).
* Turning or resampling a map of particles, domains or overlap classes mixed
  their numbers at the edges; each pixel keeps a number of the map now.
* Make stack keeps the values recorded for each image (exposure, start
  voltage, photon energy), as Append to stack does.
* The manual says that drift correction repeats the edge pixels in the border
  it moves in, and that this border is to be cropped before one measures or
  fits there; it had said that it stays empty.

STXM:

* In the Reference fit, a saved OD spectrum of a thin film (an OD below 0.1)
  added From Data Browser is an OD spectrum, as From ROI; it was taken for the
  OD of 1 nm of the material, and its map said a thickness in nm.

Backups, saved graphs and the console:

* A saved graph opens on the image it was saved with, also when layers or
  chunks were removed, inserted or flipped since; it kept only the layer's
  number, and showed an image of another energy.
* Restore from backup after work in the console: what was drawn on the image
  since the backup stays when the console only changed values (w \*= 2), as
  after a filter, and areas, lines and open profiles go back to their pixels
  after SetScale; they stayed on the new scale, off the image.
* Python console: an image made of every second pixel (``img[:, ::2, ::2]``)
  has twice the energy per pixel in its metadata, as after Binning; its XPS
  profile had its lines half as far apart. MatrixTranspose exchanges the
  energies per pixel of x and y.

1.51.1 — 23 December 2026
-------------------------

Changed
~~~~~~~

* Lines in copied graphs and images are as wide as in the window. On ordinary
  screens they came out 2 to 4 times too thin; on a Retina screen up to 2
  times, and not at all in large windows.
* Python console: arithmetic in place on a part of a dataset (``b = w[0]; b /=
  b.max()``) changes the dataset, as in numpy, and a dataset of ones and zeros
  that is as long as the axis it stands for picks points, as a condition does.
* Rotate image turns an image whose x and y have different units (a band map
  in deg and eV) by 180° only; **Rotate Axes** exchanges x and y.
* After **Append** and **Insert** nothing stays selected in the Data Browser.

Fixed
~~~~~

An eleventh search for bugs. Every line of the program was read, and random
users worked with it for a night beside a judge that knows what each window
must show. More than 200 faults were proved by running them and corrected; the
corrections were then reviewed by others than those who had written them, and
what these found is corrected too.

Images and stacks:

* Turning an image by 90° could blur it by half a pixel and add an empty row
  or column, when its x and y start at large values (stage positions of STXM
  images) or were read in single precision. The pixels are now only moved.
* A mask (Threshold), the edges and the FFT of a map of angles, such as a
  phase in radians, are no longer taken for angles themselves: binning or
  averaging them gave circular means, so a quarter of ones came out as 0.233.
  They have no unit now, and neither has a mask of other data.
* The t–z map of 4D data whose t runs up and down again (a field loop, say)
  squeezed all chunks between the first and the last value of t, each beside a
  value that is not its own. Its y axis now counts the chunks there, the
  status bar says so, and the history keeps the values of t.
* Images appended to or inserted in a stack of a DAT file that was binned
  along z changed the recorded values of its layers: the start voltage and
  photon energy, used by XPS profiles, became those of the first image in each
  bin instead of the mean.
* The manual now says what the methods of Background do: all but Polynomial
  surface fit every row, column or drawn line by itself, which also takes away
  differences between the rows.
* Resampling with linear interpolation gave no value on pixels beside an empty
  one (NaN), though they had one of their own, so gaps grew. Only what an
  empty pixel reaches is empty now.
* FFT of an image whose x or y steps are uneven, such as energies with finer
  steps at an edge, now says in the status bar that its frequencies go by the
  mean step, so that they are not taken for exact; Resampling to another size
  first makes the steps even.
* Rotate image on an image whose x and y are in different units, such as a
  band map in deg and eV, gave a sheared or almost empty image with energies
  on the axis in deg. It now turns such an image only by 180° (and flips it),
  and names Rotate Axes for exchanging x and y.
* Unpack to source from a stack that was normalised left the images their old
  unit, so ratios were read as amperes. The images now get the unit of the
  layers written into them.
* After Normalise by stack the reference stays selected in the Data Browser,
  as after Normalise by image and by line: the next stack was divided by the
  result of the one before.
* Rotate Axes on a stack whose z turns back (a field run up and down, energies
  in no order) put the layers beside values that are not their own. The new x
  or y now counts the layers, the status bar says so, and a backup keeps the
  values.
* Binning along z took the mean of the FoVRot of images turned differently
  (60° of 179.9°, -179.9° and 180°), and Rotate by FoVRot turned by it; it
  says now that they differ.
* Rotate image by 90° or 270° also moves whole pixels where the positions in
  the file have few digits.
* An image over energies that go back by a meV, as values read back from the
  instrument do, was drawn with even steps.
* Average stack: an XPS profile of the average took the start voltage of the
  first layer; it is the mean now, as with Binning.
* Append and Insert images: a second stack given images in a row got the whole
  first stack; nothing stays selected in the Data Browser after them now.
* Plane profiles, Rotate axes and the Slice viewer lost rows where an energy
  was measured twice or more (circular plus and minus): all are drawn now, one
  after the other.

Dichroism and magnetism:

* XMCD sum rules on energies in keV: Find points and Find inflection points
  use the element's distance between L3 and L2 (it was taken in eV), so a line
  before L3 is no longer taken for L3, with moments far off.
* XMCD sum rules: when w1 and w2 change to spectra in another energy unit (eV,
  then keV), the points, the split, the step width and Average go over to it.
  Before, spectra in keV gave no result after spectra in eV, and the other way
  round the edge steps came out a thousand times too narrow.
* XMCD sum rules: Yb starts with the one 4f hole of Yb³⁺. It started with the
  full shell of Yb²⁺, n_h = 0, which gave moments of 0.
* Interactive XMC(L)D: after Image > Rotate Axes on the result, Align and Show
  sum show w1, w2 and their sum on their own axes again. They were squeezed on
  the turned ones, and Apply shift moved w2 by a wrong amount.
* Interactive image calculation: unticking Second operation, or Restore, no
  longer hides w2 while Align is on.
* Interactive XMC(L)D and image calculation: with Lock ticked, the result has
  its contrast back after Align. It kept that of w1 and was black.
* Inspect XMLD Fit: after Set Dataset Scaling on the map, or on a copy of it,
  the window shows the fit of the pixel under cursor A again (it looked
  micrometres up as pixels and showed another one). It closes when its image
  is turned: the place under the cursor would be another one.
* XMLD angle maps that were not turned by FoVRot (the default of Fit XMLD
  Map): a new color wheel and new arrows start at −FoVRot also after a filter
  on the map, after averaging, shifting or adding layers, and on a stack made
  of such maps. They started at 0, so the directions they showed were off by
  FoVRot. If you added a wheel or arrows to a smoothed or stacked angle map
  yourself, check that Colorwheel rotation and Offset are −FoVRot.
* XMCD sum rules, sets of areas: areas saved on an image with a scale in µm
  average their own pixels of w1 and w2 also when these are in pixels. They
  averaged another place.
* Arrow map, Save as datasets…: block angles saved from a stack of XMLD angle
  maps, or from 4D data, are known as such: new arrows on them start with a
  period of 180° and the offset of the map. They started with 360° and 0.
* Fit XMLD map with constraints of your own (K1 <= 0 with a range of K2, or
  limits on K0): pixels whose best wave the constraints exclude now get the
  best one they allow. A few were left with a constant, or with a worse wave.
* Interactive image calculation: a formula whose values are complex (w1 +
  1j\*w2) says so, and that abs, real, imag or phase of them can be shown. It
  drew nothing, and Stats counted the real part only.
* XMC(L)D Combinations of a long series says when the result would not fit in
  the computer's memory, instead of filling it until the computer stands
  still.
* XMCD sum rules: with Swap w1 and w2 ticked the heading names the two spectra
  the other way round, as the XMCD shown is calculated.
* XMCD sum rules, the angle histogram and Inspect XMLD Fit name a dataset that
  is renamed or moved while they are open by its new name, also in the table,
  the CSV file and what they save.
* Fit XMLD map of 4D data: the History of the maps, and of the flipped or
  turned stack, says which chunk was fitted. Inspect XMLD Fit works also while
  another chunk is shown; it said that the source had changed.
* Interactive XMC(L)D and image calculation: the History of a saved result
  says which chunk of 4D data w1 and w2 were.
* Arrow map on the ``_xmld_phase`` map of a function you typed in the form K0
  + K1\*cos(2\*x + K2): the period starts at 360°, the one its K2 has, instead
  of 180°.
* Calculate and the interactive image calculation: a mask such as where(w2 >
  0.1, w1, nan) keeps the unit of w1. A masked XMLD angle map stays a map of
  axes: circular means, and a new color wheel and new arrows at −FoVRot where
  the image was not turned. They started at 0.
* XMCD sum rules: the box of an edge point shows where the point is, also
  after a number beyond its limit was typed twice.
* Pair labels of pairwise XMC(L)D named other pairs after layers were removed,
  extracted or turned round.
* Binning, averages and filters of an XMLD phase map fitted with K2 added to
  2x took plain means: -170° and 170° gave 0° instead of 180°.
* Fit XMLD map: with a typed function such as K0 + K1\*cos(2\*x + K2) the
  dialog says that K2 needs -pi to pi; the usual limits find only half of the
  angles.

Peak fitting, baselines and backgrounds:

* **Baseline**, **Spline through nodes** (as the window opens) and **hull
  spline**: before the first and after the last node the baseline could run
  far away from a noisy curve, by many times its height where the two
  outermost nodes lay close together. It goes on straight there now.
* **Baseline**, **Nodes**: dragging the range of **Fit and subtract selected x
  range** left the automatic nodes in the range before, so the baseline was
  still that of the whole curve. They are placed in the new range now, as they
  are when a mask moves (nodes changed by hand stay).
* **Peak fitting**, sets of spectra: choosing another set that also has the
  spectrum shown went back to the spectrum the window was opened on. It starts
  at the one shown now.
* **Peak fitting**, **Templates**: a **Linear** background came out shifted on
  a spectrum that starts at another energy than the one the template was made
  on, and with **Offset** and **Slope** fixed the fit was wrong. The line
  keeps its place now.
* **Peak fitting**: a component's name typed just before **Save fit**, **Run
  fit**, **Copy table**, **Export** or **Fit maps** was pressed was not used
  (the curves were saved as "C1"). A new name also keeps the fit with its
  errors now, and **Quantify** and the results of a set take it at once;
  before, the fit had to be run again.
* **Baseline**: a look at the **Auto** or **Manual** tab threw away the nodes
  put by hand on the **Nodes** tab (from **Manual** one node came back), and a
  look at another tab the line dragged on **Manual**. Each tab keeps its nodes
  now.
* **Peak fitting**, normalized XAS: dragging the pre- or post-edge region
  replaced an **Offset** or **Slope** that was typed and fixed. Fixed values
  stay.
* **Peak fitting**: dragging the handle of a line whose position and height
  are fixed no longer drops the fit, and a point of the edge steps dragged or
  typed beyond its limit goes back to where it is used.
* **Baseline**, **Auto**: **poly** with an **Order** above 16 was not the best
  polynomial of that order and differed from **Chebyshev**, by up to a tenth
  of the curve's height. Both give the same baseline now.
* **Peak fitting** and the sum rules: a K edge whose scan also covers the
  edges of a metal (O K from 510 eV on, F K up to 720 eV, C K up to 350 eV)
  was opened with that metal's two edge steps. It gets **One edge (K)** now.
* **Peak fitting**, **Edge steps (points)**: points typed or dragged were
  silently replaced when the fit range was put around the white lines and then
  the first peak was added, **Normalize** ticked or the background changed;
  the areas came out up to some 5 % off. They stay now.
* **Background**, **Tougaard** on a binding-energy axis: the text said that it
  integrates to lower kinetic energies. It is higher kinetic (lower binding)
  energies; the background itself was right.
* **Peak fitting**, **Edge steps (points)**: a typed height ratio of the steps
  went back to 2 : 1 (3 : 2) when the points were looked for again in a new
  fit range. It stays now, as the width does.
* **1D Data Processing**, **Set**: choosing a set opened its first spectrum
  and took that as the target, though the profile in front was one of the set.
  It starts at that profile now.
* Peak fitting, edge steps: points typed or dragged stay where they are when
  the fit range is put on the pre-edge peaks; they were found anew there.
* Peak fitting: Undo pressed while a component's name was being typed took
  back the change before it, and nothing could be redone; it takes back the
  name now.
* Peak fitting: an N K spectrum was given the two edge steps of scandium; it
  starts with one edge now.
* Baseline, Manual: Fit of a gauss or lor baseline found nothing unless a node
  was moved first; the second node starts on the top of the curve now.

Profiles:

* Copy values (⇧⌘C) of a complex profile shown as Real + imaginary copied the
  logarithm of the imaginary part while the graph's y-axis was logarithmic. It
  copies the values now.
* A Z profile on a scale set by hand (Set scale) was drawn, and saved, the
  wrong way round after Flip Stack. Each layer keeps its value on the scale
  now.
* A scale set with the cursors (Measure > Scale) of a z profile or a saved
  profile is let go when its x-axis is rescaled. It was multiplied onto the
  new numbers, so a distance of 1 µm could read 0.05.
* The line above a saved profile's graph follows its data: it kept the number
  of points of when the window was opened.
* A click on the image no longer undoes the zoom of its t profile, nor that of
  a z profile whose scale was set by hand.
* With Spacing on, Scale in a line profile no longer brings the two Measure
  cursors back among the spacing lines.
* The line on an image goes with its last profile window again also after the
  Spaces panel had hidden that window once.
* With Measure on over a plane profile, the report no longer keeps distances
  in the scale of the stack before when the plane profile of another one is
  drawn.
* Expression… on a profile no longer refuses a calculation with w1 alone
  because another curve on the graph has no values.
* The record of a calculated curve no longer names Compare's dataset as its w2
  when Compare had no curve and w2 was another one.
* With Compare on, the first profile of another image could be compared with
  the wrong part of complex data (a phase with a magnitude), and had no second
  curve after a line on a plane profile.
* An XPS profile measured in a second window of an image, on another layer,
  had that layer's spectrum on the energies of the first window's layer (its
  start voltage and photon energy). It takes those of the layer measured, and
  follows the window its line is in.
* Compare with a complex dataset draws the part its window shows at once when
  Show as is changed there.
* The first or last point of a calculation with Compare's curve (w1 / w2) in
  an XPS profile was often empty at low energies, by a rounding of the
  energies. It has its value now.
* Presets > Restore saved parameters of a z profile says when the saved area
  is off the image; it said "Restored", while the graph stayed that of another
  image.
* On a logarithmic axis (right click > Plot Options > Transforms) the second
  curve of Compare is drawn where the axes read its values. With Log X it
  stretched the graph to 10¹⁰⁰, with Log Y the right axis was wrong.
* An open z profile of the summed intensity came back as the mean when the
  experiment was opened again. It comes back as it was saved.
* The plane profile of a stack whose z values turn back (a field run up and
  down) was empty or had its rows at wrong values. Its vertical axis is the
  number of the layer then; the record of a saved one keeps the values.
* 1D Data Processing stays on the curve in front when you step through the
  layers or click the image: it went to another open profile, and took away
  the region being set for Region mean or Region max.
* XPS profiles from saved settings names the profiles it had to put on the
  kinetic energy scale; they came without a word among those on binding
  energy. An XPS profile hidden by the Spaces panel while the layer changed
  comes back with that layer's start voltage.
* The plane profile of an Interactive XMC(L)D result follows its line and the
  result; it stayed, and was saved, as it was first drawn.
* Plot XPS profile on an Interactive XMC(L)D window says to save the result
  first; it opened a window that stayed empty.
* Closing an XPS profile removes its Low KE / High KE guides and the
  Dispersion dot from every window of the image; with two windows they stayed
  in one.
* An open line profile goes on following its image when Line Profile is chosen
  on another one and no line is drawn there yet; before, it kept old values,
  and Save stored them. A line that was only hidden comes back with its own
  profile.
* 1D data processing lets go of a profile hidden by a space when its image is
  closed or removed.
* A profile that was hidden by a space while its image was changed shows, and
  saves, the right values after the experiment is saved and opened again.
* 1D data processing names the image of an XPS profile window also before its
  line is drawn.
* Restoring the saved parameters of a line or XPS profile takes an open plane
  profile of the image along to the restored line.
* The graph of a profile shows the whole curve also when its values are more
  than a million times larger than those of the profile before it.
* The Saved profiles window keeps the histogram of a plane profile open, with
  the contrast and colors set in it, when another profile is saved.
* After Restore from Backup an open Z profile shows, and saves, the values of
  the restored image also when a window of the backup was open and the image
  had been turned or resized.
* The Scale of Measure on a line or plane profile is let go when Set dataset
  scaling, the console or Restore from backup gives its image other pixel
  sizes: distances were off by their ratio.

Slice viewer, particles, band maps, composites and Edit data:

* Particle analysis with Separate touching particles (the default) left out
  whole particles that lie near a larger one, the more the larger the
  Watershed peak distance. Every particle found is kept now, and cut only
  where it is narrow.
* Particle analysis, Save map: the map of one layer of a stack names the image
  it was made of, keeps that image's FoV rotation only, and its particle
  numbers no longer carry the unit of the image.
* Edit data follows its dataset when that is binned, cropped or loses layers
  too: the table went on showing the old numbers, also when Edit data... was
  chosen again.
* RGB composite… on a saved composite shows it as it was made also when one of
  its maps was processed since (it could be all black); on a class map the
  window names a map that gives other classes by now.
* RGB composite: the Layer box follows a stack that loses or gets layers while
  the window is open (it named a layer that was not the one shown).
* Overlap classes: Otsu's threshold follows a map whose values became very
  small while the window is open (it was rounded to 0, and every pixel counted
  as present).
* The Slice viewer of a stack whose z values turn back (a field run up and
  down) or are all alike drew its layers at wrong heights, or not at all. Its
  two upper views count the layers then; the boxes, the curves and saved
  profiles have the values, and of two layers at the value typed the nearer
  one is taken.
* Convert Angles to k gave no value at normal emission (k = 0) when the point
  beside it had none, though it was measured; gaps grow no more than the
  interpolation reaches now.
* Convert Angles to k could leave the last measured point of the k axis empty,
  by rounding.
* Edit data showed positions in its row and column titles with four digits
  only, so energies in steps of 0.05 eV read 778, 778, 778.1, 778.1. They show
  as many digits as tell them apart.
* A slice saved from the Slice viewer across x or y of a stack whose z values
  turn back or are all alike has the numbers of the layers along y, as the
  view shows it; its history keeps the values.
* Particle analysis, Adaptive local: the record of the map has the block size
  used, which is smaller than the one typed on a small image.
* Particle analysis on an uneven x or y axis gave a wrong centre (2.9 for a
  particle from 1.1 to 18 with fine steps in its first half) and a wrong
  eccentricity; each pixel counts with its own place and size now.
* Particle analysis, FFT filtering and Robust PCA background draw an image
  with an uneven x or y axis with each pixel at its place, and a click selects
  the particle under it.
* FFT filtering of an image with uneven steps along x or y says at the axis of
  the transform that its frequencies go by the mean step.
* The RGB composite draws maps with an uneven x or y axis with each pixel at
  its place.
* Particle analysis with Dark particles and a rolling-ball radius left the
  uneven background in and dug at the particles instead; it now takes away the
  background above them, as it does under bright ones.
* Spectral PCA, Load I0 spectrum…: a text file with the stack's own energies
  was refused when these differ in the fifth digit after the point, as
  single-precision energies do.
* Particle analysis with a rolling-ball radius: changing the threshold from
  Otsu to Manual starts from the level Otsu used; it started from that of the
  image with its background, and found nothing.
* Slice viewer, Draw path and Draw area: a drag that began on a cut line, such
  as from where the cuts cross, moved the cut and drew nothing; it draws now.
* Particle analysis on an image whose x and y have different units named the
  equivalent diameter in the unit of x.

Drift correction, scripts, Quantify and STXM:

* The headless alignment (python -m pyathina.batch_align) no longer writes
  over its own input: --save-shifts or --save-transforms with the input's name
  without .npy replaced the data by the table of shifts. Two results with the
  same name are refused.
* On the command line, --param apply_all_layers=False (as Python writes it)
  means false: it counted as true, and the filter meant for one layer went
  over all of them.
* Quantify says when an element is counted twice because the two lines of its
  doublet (Fe 2p3/2 and Fe 2p1/2) were fitted as two components: leave one of
  them out, or fit them as a doublet. Fe2O3 came out with 57 % Fe instead of
  40 %.
* Images made with session.apply (scripts, notebooks, the command line) no
  longer carry the text, shapes and distance marks of the image they were made
  from, which stood on the wrong layer or place; scale bars and color wheels
  stay, as with the menu commands.
* STXM reference fit: the range of energies chosen is converted when the
  stack's energies change from eV to keV or back, also when a map's fit is
  brought back; it collapsed to the last energy, and nothing could be fitted.
* Images rotated and processed further by Repeat Processing remember the
  rotation: without a FoVRot in their metadata they counted as unrotated, and
  the Arrow map did not warn that its map and its image are turned
  differently.
* The headless alignment's --auto-roi looks at the magnitude of complex
  images, as Auto drift does; it looked at their real part.
* Levels that Al Kα cannot excite (Si 1s, Au 3d) have no sensitivity factor
  any more in the Photoemission database and in Quantify's Al Kα table: a
  placeholder of the source, 0.0001, was used as one, and gave such an element
  99.99 %.
* Quantify: a σ typed in Mb counts with the Yeh–Lindau cross sections only,
  and one typed relative to C 1s with the Al Kα table only. It was kept as it
  was when the other table was chosen, in the wrong unit.
* The history of Apply saved names the interpolation really used for
  corrections that turn, scale or skew layers: linear, whatever Preferences
  say.
* Manual drift: the anchor and the start of Linear drift stay on their pixels
  when the axes are rescaled (µm to nm) before the correction is applied; the
  layer was moved out of the picture. Linear drift no longer ends in an error
  when the layer it started on was removed meanwhile.
* The Reference frame of drift correction follows the layer shown also after a
  stack with more layers was in front, and a frame chosen by hand stays after
  a run, Restore or any other change; the next run took the layer shown
  instead.
* Apply saved, pressed on the stack that was just drift corrected (its button
  lights up then), no longer moves the layers by the same shifts again; it
  says that the stack has these corrections already.
* Reversing the rows or columns of a drift corrected stack in the console
  drops its saved drift corrections, as Rotate image does: Apply saved moved a
  partner stack the wrong way by them.
* Reference fit takes the ROI of a stack also when another window of the same
  stack is in front.
* Drift correction, 4D data: Apply saved, pressed after Drift with the same
  chunk shown or with All chunks, moved that chunk by its corrections a second
  time.
* STXM reference fit: the fit of the ROI follows when another chunk of 4D data
  is shown; it stayed that of the chunk before.
* STXM element map: with two windows of one stack, Shown could take the layer
  of the other window.

Figures, copies and exports:

* Export graphics as SVG of a zoomed image: text, shapes and the arrows of an
  arrow map that reach beyond the part in view no longer lie over the axes and
  the page.
* A graph copied with Cmd+C or a Copy button has its curves, grid and axis
  lines as wide as in the window; they came out 2 to 4 times too thin. In PNG,
  TIFF and JPEG figures the arrows of an arrow map keep their line width at
  any resolution, as in PDF; at 600 dpi they were hairlines.
* Export graphics with the histogram: its numbers take the text size chosen,
  as the axes' do, and its axis is drawn 1 pt wide instead of as a hairline.
* A stack of images one column wide, exported as TIFF, is one image a layer
  for other programs too; it was a single image with a row for each layer.
* Export graphics of a window with empty space beside the image (1:1 on): a
  scale bar, color wheel or label pinned to the window stays at its place over
  the image; it moved towards the middle.
* A saved graph of an image whose energies are in uneven steps follows a later
  Set scaling; it came back beside the image and asked about a changed
  drawing.
* An arrow map in an SVG figure shows its arrows in every program; macOS's own
  SVG reader filled the whole image with their color.
* The record of where a Slice viewer profile was taken stays right after Set
  scaling of its stack: the energies of a line or area were changed with y.
* A CSV or text export that cannot be finished, on a full disk for example,
  leaves the earlier file of that name as it was; it was cut off.
* Style > Fill to zero shows under a curve of the default color in the dark
  appearance; it was black on black.
* PDF and SVG figures of maps with few rows (energies, angles) stay sharp in
  Preview along that axis too; the rows were smeared into each other. Those of
  images with an uneven axis no longer take gigabytes of memory.
* A scale bar or color wheel moved with the arrow keys, or pinned to the
  window after a pan, stays in view when you zoom in, as after dragging it.
* The histogram in an SVG figure looks as in the window in every program.
* The axis numbers and labels of an SVG figure made on the Mac have a font
  like the window's in browsers and on other systems; they came out in Times.
* After Export graphics the image window looks exactly as before; its y axis
  could stay wider and the image smaller when the figure had longer numbers.
* An arrow map in an exported figure looks as in the window at any size and
  resolution: in small PDF and SVG figures its lines were so wide that they
  hid the arrowheads.
* A PDF figure with the histogram has its color bar on a Mac too; there a
  hatched box stood in its place.
* An SVG figure of an image with an uneven axis (energies with finer steps at
  an edge) shows the whole image also in programs that read it with macOS's
  own means.
* Copy of an image window, a plane profile, the Slice viewer and a polar plot:
  lines are as wide as in the window; they were 2 to 4 times too thin.

Files and experiments:

* A backup (``_undo``) copied alone from another experiment, or whose dataset
  in a damaged experiment cannot be read, is an ordinary dataset now; it could
  only be looked at, not renamed, copied or processed.
* Columns of a text file named with µm or µs after a slash (``x/µm``) come
  with that unit; it was taken as a part of the name.
* Text files whose first column is empty (a sheet that begins in column B,
  lines that begin with a tab) load; they were refused with "fewer than two
  points". Beside a channel that is empty throughout, the other columns keep
  their names and units.
* An experiment opens again when a dataset came from an HDF5 file with an
  attribute called ``__type__``.
* Waves of old Igor versions with something in a field that Igor says to
  ignore open again; 1.51.0 called them cut off.
* Browse…, and a load with an HDF5 import profile without a data path, say
  when a file that the HDF5 file links to is not there; so far only Load did.
* Datasets called like scan and scan_0, copied with their backups from another
  experiment to where there is a scan already, keep them; the first one could
  not be restored any more.
* An experiment in which the record of a folder is damaged opens in part too:
  all its datasets are there, those of that folder in one called *unread
  folder*. It did not open at all.
* Elmitec DAT images whose field of view is written with a decimal comma
  (``2,5 µm``) get the right scale; it was read as 5 µm.
* **Load files by name** and **Load ID…** leave out an athina experiment whose
  name matches (``Fe-0042-result.h5`` beside the images of run 0042): its
  largest dataset was added to the stack as further layers.
* A virtual HDF5 dataset that can still grow loads again when one of its raw
  files is not there; 1.51.0 stopped with an error.
* **Clean Up Experiment…** shows the right folder of datasets with a slash in
  their name, as all from HDF5 files have; a part of the name stood in the
  Folder column.
* When more than two files could not be imported, the status bar says how many
  more there are.
* In **HDF5 Import Profile…**, choosing the same **Preset** again brings its
  paths back after a file was opened to look at.
* In an HDF5 import profile, images put into the metadata table by a
  double-click are left out, and the preview says so; loading with such a
  profile took minutes and all memory.
* When the data path of an HDF5 import profile names a group, a text or a
  list, the message says so instead of "'Group' object has no attribute
  'ndim'".
* A backup that an earlier version copied from another experiment without its
  dataset, and saved, is an ordinary dataset when the file is opened.
* HDF5 import profile: New profile kept the name of the profile before it, and
  saving replaced that one without a question.
* HDF5 import profile: an image whose x or y positions are missing in part (a
  stopped scan) opened as an empty window or not at all; that axis is numbered
  now, and the status bar says so.

Console:

* In the Igor console, MatrixFilter avg (and ImageFilter avg) on an image with
  a NaN or INF pixel changes only the pixels around it; everything to the
  right of it and below it became NaN.
* In the Python console, reading a dataset with two lists of numbers, as in
  stack[0, ys, xs] or stack[np.nonzero(stack > 5)], gives those points, as in
  numpy; it gave every row of the one list with every column of the other, so
  that a mean of chosen pixels was wrong.
* In the Igor console, MatrixTranspose, FFT and IFFT keep an image's z value
  (its photon energy); it became 0 without a unit.
* Layers taken out of a stack in the console (stack[5], stack[1:], stack[::-1]
  in Python, part = stack[][][5] in Igor) take their own start voltages,
  photon energies, saved drift and marks along; they kept those of the whole
  stack, so that an XPS profile read the start voltage of the first layer.
* Images joined with Data > Concatenate… keep the values recorded with each of
  them, such as its start voltage; every layer had those of the first image,
  so that XPS profiles of the others were shifted.
* In the Python console, arithmetic in place on a layer taken from a stack,
  such as for ``_layer`` in w1: ``_layer`` -= ``_layer``.mean(), changes the
  stack, as with numpy; it changed nothing and said nothing.
* In the Python console, arithmetic with pixels picked by a condition from an
  8- or 16-bit dataset, such as counts[counts > 100] \*= 2, no longer wraps
  around (300 became 44).
* In the Python console, arithmetic on a part such as stack[0, 0:3, [0, 1, 4]]
  \*= 2 (a layer, a range of rows, a list of columns) works on the right
  pixels; it exchanged some of them or failed.
* In the Igor console, FindLevel, FindLevels and FindPeak on an image with a
  scaled x axis give the place in x, as WaveStats does; they gave the point
  number, although /R=(x1,x2) is read in x.
* FFT in the Igor console prints a note when an axis has uneven steps: it
  takes them all as the first, so that the frequencies are not those of the
  data.
* In the Igor console, a dimension cut to one point (Duplicate/R=[3,3],
  Redimension/N=1, DeletePoints) keeps its step: DimDelta gives it, and points
  added later follow with it; it became 1.
* In the Igor console, counts[bins] += 1 counts a point that the index wave
  lists several times as often as it is listed; it counted it once.
* Print of a part of a wave in the Igor console (Print w[10,12], Print
  stack[][3][2]) names the points, column and layer it shows; it numbered them
  from 0.
* A Python function used in the Igor console works on a copy when it changes
  the dataset it is given; it changed the dataset itself, and Undo could not
  bring it back.
* In the Python console, a mask made on one line (mask = stack > 100) picks
  its pixels on the next one (stack[mask] = 0); it cleared the first two
  layers of the stack instead, without a word.
* In the console, pixels masked with numpy (np.ma.masked_where(stack > 8,
  stack)) are stored as NaN; they came back with their old values.
* The console's Undo no longer leaves the note of the wave that Duplicate/O
  copied, and a note typed since stays.
* The console's Undo of SetScale takes the places of an image's saved profiles
  back also when no window of the image is open.
* In the Python console, layers taken by their energy (stack.sel(z=708,
  method="nearest"), .isel, .sortby) keep the start voltage, photon energy,
  source file and saved drift of each layer; they had those of the whole
  stack.

Image window, Operations panel and Data Browser:

* The rectangle that Use ROI puts on an image can be resized by its corners
  also where the x or y axis runs from high to low.
* A polygon drawn around the whole image takes all of it: it missed one or two
  of the outer rows and columns, which ones depended on the axes. On an image
  of one row or one column, Shift-drag draws a rectangle.
* An image window zoomed to a part that is then cropped away shows the whole
  new image instead of nothing.
* After Set Scaling…, Previous view (Command-Z) goes back to the same part of
  the image as before it, and a marquee stays on its pixels.
* A line or a polygon ROI that was turned (Option-drag) stays where it is on
  the image when the image is scaled (Set Scaling…, SetScale); it jumped
  elsewhere, and its open profile with it.
* Combine as complex… sets "Phase in degrees" also for a phase whose units are
  written "degree" (as in NeXus files) or "Degrees"; it offered radians.
* After Clear in ROI Draw, Plot line profile (L) lets you draw a new line: the
  cleared one came back, with an empty profile window, and none could be
  drawn.
* Z-profile in the menu of the rectangle ROI is of the rectangle also when a
  circle, ellipse, polygon or point is on the image too (Use ROI and Auto
  drift add the rectangle to them): it was of the other area.
* Scaling an image on which the Circle or Ellipse tool was only clicked, not
  dragged, showed "float division by zero" again and again.
* Robust PCA shows a layer with an infinite pixel (from a division by zero)
  with the levels of its other pixels: for data from files, which are in
  single precision, it was black.
* After a command given with ⇧ or ⌘ (⇧⌘M Make stack, ⇧F FFT) only its result
  is selected in the Data Browser. The images it came from stayed selected
  too, so that Remove (⌘⌫) offered to remove them with it.
* A dataset ⌘-clicked off in the Data Browser stays off: Display, Rename, Show
  metadata, Set dataset scaling and the preview took it all the same, and it
  was selected again as soon as an image window closed.
* Datasets dragged from the Data Browser onto a tool stay selected. The folder
  they passed over was selected in their place, and the next command was about
  that folder.
* Edge detection no longer refuses OK for a matrix size or a threshold typed
  for another method, in a box that is greyed.
* The I₀ dataset picked in the STXM tab shows its new name after a renaming,
  and "(pick a dataset)" once it is removed or another experiment is open.
* File > Clean Up Experiment shows the whole shape of 4D datasets, with their
  chunks, as the Data Browser does; it showed that of one chunk.
* The operations panel is no longer left greyed when a drift correction ends
  while an Interactive XMCD window is in front, and renaming a dataset during
  its drift correction no longer switches the panel on again.
* The Target line of 1D data processing shows the new name when the saved
  profile it works on is renamed.
* The pre-edge and on-edge layers in the STXM tab stay as they were when a
  stack's window comes to the front again; On-edge took the layer shown by
  itself (Shown does that).
* The tooltips of Auto drift and Rotate (meta) explain what the buttons do;
  with an image in front they only repeated the name.
* In Browse experiment, Copy to Current Folder is greyed while the filter
  hides everything selected; it was live and did nothing.
* The Preview of a dataset without points says so; it showed the picture of
  the dataset selected before.
* Set dataset scaling refuses the same start and end for the x or y axis of an
  image, or the axis of a curve: all points came to lie on one place, and the
  image was drawn without width.
* "From" in the STXM tab stays as you pick it for a stack. After another
  window had been in front it went back to athina's guess, and an element map
  of optical densities made elsewhere was calculated as if they were
  intensities.
* In the command palette (⌘K), Enter runs the first listed command that
  applies. It did nothing when a greyed one stood above it.
* Circular plus and minus read back a few meV apart: the value under the mouse
  in the Slice viewer and in plane profiles was that of the other layer nearly
  everywhere.
* On images with an energy measured twice or more (circular plus and minus),
  the status bar, cursor A, the Point tool, polygons, ellipses and clicks in
  the Slice viewer take the row drawn at that place; they took the first of
  the pair.

Windows, menus and unsaved changes:

* On Windows and Linux, Ctrl+S (Save), Ctrl+Shift+S, Ctrl+O, Ctrl+N,
  Ctrl+Shift+I and Ctrl+K now work from every window, as on the Mac; with an
  image or a graph in front they did nothing. Ctrl+, opens the Preferences
  there too.
* With the Utilities menu hidden (Windows, Linux), Ctrl+K opens the Command
  Palette again.
* Image > FFT Filtering… and Set dataset scaling in the Command Palette are
  available whenever a dataset they work on is selected in the Data Browser;
  they were greyed out until an image window was open.
* With autosave on and a notebook open whose title ends in a space (or is
  another notebook's, or empty), athina marked the saved experiment as changed
  at every autosave. The notebook's window now shows the title that is kept.
* Right after File > Open Experiment… the title bar could show unsaved
  changes, and quitting asked to save an experiment that was only looked at.
  Windows that take their places on the screen no longer count as changes, nor
  does a window moved and put back.
* athina asked to save the experiment after nothing but a click on another
  image window. It no longer does.
* An experiment made by a script or by an older athina counted as changed
  after an autosave, or after a save that was cancelled. It no longer does.
* The mark of unsaved changes in the title bar now also comes on after zooming
  a graph, after Lock in an image window and when the Operations Panel is
  shown or closed: quitting asked to save these without the mark.
* With an Interactive XMC(L)D window in front, the Data Browser no longer
  marks another image as the active one.
* With three windows of one image open, closing one in the background made
  another one than the front window the active one: Save Layer, profiles and
  the other tools took its layer and areas.
* File > Open Experiment… moved the image windows that had been on a second
  monitor onto the screen of the Data Browser. They open where they were now.
* Closing one of several image windows, or a saved profile's window, now also
  shows as an unsaved change in the title bar, as quitting asks about it.
* With two windows of one stack open, turning the wheel over the one behind
  changed the drift correction's Reference layer and what Shown takes in the
  STXM panel. Both now follow the window in front.
* On Windows and Linux the menus worked as if the Data Browser were in front,
  as a click on its menu bar brings it there: with another image in front,
  View > Slice Viewer, Particle Analysis and the PCA tools opened the dataset
  selected in the list, Edit > Undo took back the last move in the Data
  Browser, and Info Cursor was greyed out. They now work on the window that
  was in front.
* The marks of saved profiles on an image, and the Saved profiles window,
  follow the console and its Undo at once; a result made of a saved profile no
  longer marks the image a second time. An object drawn after that can be
  undone again.
* An open metadata window follows what is drawn or marked on its image.
* An image window in a Linked view no longer changes its layer when the other
  image is processed.
* The Angle histogram window names a renamed image by its new name at once.
* The number on the Orphans button of the Spaces panel follows when a dataset
  with a hidden window is removed.
* The Drawing Tools are greyed when there is no image to draw on (none open,
  or a protected backup in front).
* After Open the image that was active is the active one again also when its
  first window belongs to a space that is not shown.
* A typed note, Tight and the layer and tab of the Saved profiles window show
  as unsaved changes in the title bar.

1.51.0 — 23 December 2026
-------------------------

Changed
~~~~~~~

* **athina's icon**, the owl with the name under it, has rounder brows and a
  golden beak. As before, the standalone apps have it once they are downloaded
  again: an update from inside athina leaves the app's own icon as it was.

Fixed
~~~~~

A tenth search for bugs, this time from outside: experiments and settings of
older versions, damaged and half-written files, names and numbers of other
languages, work in the background while you go on, every command on every kind
of data, long sessions, and numbers that can be worked out in two ways. Each
fault was proved by running it; each fix has a test that failed before it and
was reviewed by someone who had not written it.

Numbers that came out wrong:

* In an XPS profile window, **Measure > Calibrate** multiplied the energies
  themselves: with the splitting of a doublet put right by 2 %, a line at 98
  eV read 99.9 eV, while Save and Peak fitting kept the energies from before.
  It now sets the energy per pixel (EPP) from the two cursors, and STV stays
  at the middle of Low KE and High KE.
* **Quantify** with the **Al Kα table** gave too much of gadolinium, cerium,
  erbium and thulium when they were measured by Gd 4d (1.69 times too much),
  Ce 4d (2.4 times), Er 4f or Tm 4f (1.8 times): the table had the sensitivity
  factor of only one of the two lines of these levels. The missing four
  factors are added, from Scofield's table. Yeh-Lindau was right.
* **Quantify** counted a line twice when its fit had been saved twice (with
  another background, say) and its Peak fitting window was closed: equal parts
  of two elements became 67 to 33 %. It lists such a fit once, as it was saved
  last; the lines of a survey spectrum, fitted one after the other in one
  window, all count. It says so when one level of an element comes from
  several fits.
* Set scale in a z profile or t profile window moved the energies of a scan
  with uneven steps (finer ones at the edge, say), also when OK was pressed
  without a change: a peak at 708 eV went to 706.9 eV in the graph, in what
  Save kept and in Peak fitting. Uneven points now keep their places, and OK
  without a change changes nothing.
* In a z profile with a scale of your own (Set scale), Compare paired the two
  stacks layer by layer: the curve of a stack scanned the other way was drawn
  mirrored, one that starts at another energy too far to the side, and w1/w2
  divided those values (up to 8.6 where 1 was right). The compared energies
  now move along with the graph's.
* Compare in a line or XPS profile window took the layer of the same number:
  of a stack scanned from 720 to 700 eV the one at 714 eV beside a line at 706
  eV, and w1/w2 came out 4.3 where it was 1. It takes the layer of the same
  energy now, as XMC(L)D does, and the legend names it.
* **Normalise by line**, and **Calculate OD** with a stack as I₀, divided by a
  reference recorded at other energies layer by layer without a word (0.78
  where 0.90 was right, for a scan with as many points and half the step). It
  is refused now, as an I₀ spectrum was, and a scan in the opposite direction
  is turned round first. The manual said that Normalise by line divides image
  lines; it divides each layer by one number.
* **Calibrate energy…** in a z profile with a scale of its own (**Set
  scale**), and **Every spectrum of its dataset** in Peak fitting opened from
  one, worked the shift out on that scale and added it to the stack's own
  energies: a line came to 708.5 eV in the stack where 710.5 was asked for,
  and stayed at 710 on the graph. athina now says to take the scale off first
  (**Set scale > Use source scale**), or to use **Data > Change Scaling…**.
  The same command of a t profile whose chunks are energies added the shift to
  the axis of the layers (times, say); it is off there now and says why.
* **Compare** in an XPS profile drew the other image with the start voltage
  and photon energy of the first, so that lines at the same energy did not lie
  on each other. It now takes the ones recorded with that image; one you typed
  in the window holds for both. On an image with pixels of another size (a
  binned one) it also had wrong energies, and there as in a line profile it
  averaged a wider or narrower strip of the sample.
* XPS parameters used on an image with pixels of another size (**XPS profiles
  from saved settings**, **Presets > Restore saved parameters** on a binned or
  resampled copy) gave wrong energies: after Binning 2 x 2 the lines of a
  spectrum came out half as far apart, and the strip took in twice the width,
  in a line profile too. The energy per pixel and the width are now converted
  to the image's own pixels, and an energy per pixel in the metadata follows
  **Binning** and **Resampling**.
* The XPS profile window opened with athina's own energy per pixel and work
  function also where the image's metadata record them, so its energies
  differed from those of XPS profiles from saved settings (0.89 instead of
  1.60 eV between two lines). It opens with the recorded values now; one you
  type instead stays.
* On an axis called just "Energy (eV)" the Tougaard background of
  **Background…** was always made for kinetic energies: for a spectrum over
  binding energies it came from the wrong side, and the area of the line was
  wrong. It takes the end of the curve with the higher background for the high
  binding energies now. **Peak fitting** opens such a spectrum on binding
  energies, as before, and says after a fit when they look like kinetic ones.
* In **Peak fitting**, a template of your own saved from a spectrum in eV was
  applied to one in keV (or meV) by its numbers, with lines at 708 keV; its
  energies are now converted. A template made on a kinetic-energy axis is no
  longer put on a binding-energy axis, nor the other way round: the window
  says why.
* **Calibrate > Every open fit** in Peak fitting moved spectra on a
  kinetic-energy axis the same way as those on a binding-energy axis, and so
  twice as far off as they were. They now move the other way (a line 0.6 eV
  lower in binding energy is 0.6 eV higher in kinetic energy), and the status
  bar says so.
* **XMCD sum rules** opened on the image in front, with nothing selected, took
  the second spectrum from the first stack of its size in the experiment: with
  two scans in folders of their own, one of the other scan. It is looked for
  in the same folder first. Where a list of datasets has a name twice (w1 and
  w2 of XMC(L)D and the sum rules, I₀, RGB composite, arrow map, Quantify, the
  Window menu and others), it shows the folder too: ``cp [scan1]``; before,
  the two could not be told apart.
* A **Color wheel** on a map of angles in radians (a phase extracted from
  complex data, say) showed two flat halves instead of the image's colors. New
  wheels are right on maps in degrees, radians and mrad; open one from before
  with **Edit color wheel…** and press **OK** to put it right. The **Angle
  histogram** takes the wheel's colors on such maps too.
* Compare on a profile of complex data (ptychography) drew the magnitude of
  the other dataset over the phase of the first, unless that dataset's own
  window showed the phase too. It takes the same part of both now, and the
  legend names the part.
* Inspect XMLD fit with a turned copy of the angle map in front showed the fit
  of another pixel than the one under cursor A (60° beside −75°), and Save
  kept that one. The cursor goes to the fit's own angle map then.
* **Inspect XMLD Fit** open while the fitted stack was cropped or got another
  x or y scale showed, and saved, the fit of another pixel than the one under
  cursor A.
* Particle analysis with a Manual threshold left out the pixels exactly at it:
  a mask or label image with the threshold at one of its values lost that
  value (0 particles where there were two). They count now, as in Threshold
  and Segment.
* Sum chunks gave the sum of the other chunks where one of them is empty (the
  corners a rotation leaves, say), a smaller number that looked like a value.
  It leaves the pixel empty now; the manual lists how each average and sum
  treats empty pixels.
* The standard deviation of **Spacing** in the profile windows was that of a
  whole population: too small by 29 % for two spacings and by 13 % for four.
  It is now that of a sample, as **ROI stats** gives it, and so are those of
  **Stats** in Interactive XMC(L)D and of the clusters in Spectral PCA. With
  **Reciprocal** on, Spacing's average is now called the average of the
  reciprocals, which it always was.
* A curve on a binding-energy axis dropped onto a graph of kinetic energies,
  or the other way round, was used in w1 / w2 by its numbers, as both are in
  eV. The status bar now says that the two axes differ, and calculations with
  such a curve are refused, as for curves in other units.
* The results of **Normalise by image**, **by line** and **by stack** kept the
  unit of the source ("A" beside a ratio). They have none now.
* The areas in the table of **RGB composite > Overlap classes** were wrong for
  images with an uneven axis (pixels of different widths): each class now adds
  up the areas of its own pixels.
* The photoionisation cross sections of V 3d and Ru 4d below 17.7 eV, Ne 2p
  below 27.4 eV and Tl 4f between 150 and 157 eV were wrong (V 3d 233 000
  Mbarn at 16.7 eV, where it is 4.6): the first value of these curves is wrong
  in the published tables. They now begin at the next energy of the tables.
* **Export CSV…** of the Arrow map has a new last column, the direction in
  which each arrow is drawn on the image: the angle column is the map's own,
  without **Offset** and **Anticlockwise**.
* **Particle analysis** did not open ("Too many bins for data range") on an
  array of islands of one size, and **Update** failed the same way: their
  areas differ only in the last digits.

Stacks, maps and commands:

* Make stack forgot the unit of the values: a stack of XMLD angle maps, or of
  other maps of angles, was averaged, binned, turned and filtered as plain
  numbers (88° and −88°, which are 4° apart, gave 0° in place of 90°). A
  stack, a saved plane profile and files loaded as one stack keep the unit
  now; when the images have different ones, or XMLD angles are mixed with
  other angles, the stack has none, and the status bar says why. Insert,
  Append and Combine into 4D gave images of another unit that of the first
  dataset; now the result has none, and it is said.
* A drift correction by parts of a pixel (**Drift**, **Auto drift**, **Manual
  drift**, **Apply saved**) interpolated the numbers of a map of angles, which
  left a line of wrong angles along every border between −90° and 90° or −180°
  and 180°. In a map with such borders each pixel gets its nearest pixel's
  angle now, as with **Rotate image…**, and the status bar says so.
* **Average Stack** and **Average and Delete Stack** of a stack with a layer
  that has no values at all (the XMCD of two dark images, say) gave an empty
  image, and the second deleted the stack for it. Such layers are left out now
  and named in the status bar; when the average would have no value anywhere,
  nothing is made or deleted.
* **Insert before layer** and **Append to stack** left the values recorded for
  each image (the exposure and start voltage of DAT files, the photon energy
  an HDF5 import profile reads) as they were, so layers got those of other
  images, and an XPS profile a wrong photon energy. Each layer has its own
  now. Resampling along z, Rotate axes, Swap layers and chunks, Combine into
  4D and Concatenate no longer keep such values for layers they do not belong
  to, and Extract range, Flip and Remove take the values of HDF5 files along.
* **Data > Concatenate…** of spectra or profiles saved in athina (Z, t and
  line profiles, angle histograms), Redimension and Insert Points into an
  image lost their axis: the image's rows ran 0, 1, 2… px, and the first
  energy stood on its layer. The rows keep the energies and their unit now, as
  those of waves made with Make do.
* **Data > Split…** of an energy stack into its images (``SplitWave`` with
  /SCL=1) put every image at z = 0, and **Concatenate…** of them numbered the
  layers 0, 1, 2… Each image keeps the energy of its layer now.
* **Rotate image…** by 90° and **Rotate (meta)** of an image of one row or one
  column (a cut kept as an image) lost its pixels. Quarter turns keep them all
  now; any other angle, which would leave none, is refused with a message.
* A value typed in **Edit data**, then **Flip Stack**, then **Apply** and
  "Overwrite" put every layer under another layer's energy. **Apply** says now
  that the x, y or z values changed and writes nothing.
* **Apply saved** pairs layers by their number, also when the two stacks were
  scanned in opposite directions; the status bar says so then.
* **Average Stack** is greyed out for a single image, where it did nothing.
  The message of **Insert** and **Append** on 4D data names the menu that
  extracts a chunk.

Saving, opening and exporting:

* When the disk failed while an experiment was being saved (a USB stick pulled
  out, a network drive that went away, a disk that another program filled),
  athina could end at once, and the unsaved work was lost. It now says what is
  wrong, the file saved before stays whole, and the experiment can be saved
  somewhere else.
* With one experiment open on two computers (through a cloud drive or a
  share), the one saved last replaced the other's work without a word. Save
  now asks when another athina has saved the experiment since you opened it,
  and suggests Save As….
* After you renamed or moved the folder of an open experiment, Save made the
  old folder again and put the experiment there, while the renamed folder kept
  the version of before. athina says now that the folder is gone and asks
  where to save.
* Raw data could be written over in three ways: an experiment made with
  "pyathina cli import" offered the raw file's own name in Export >
  Image/stack; Save image in the Plane profile window replaced a raw file
  picked in its dialog; and the tables saved as CSV (peak fits, sum rules,
  particles and others) a spectrum loaded from a CSV file. athina refuses that
  now, as the other exports do.
* Saving onto a write-protected experiment (read-only, or Locked in the
  Finder) replaced it without a word on the Mac and Linux, and on Windows
  failed with a puzzling message and left a copy of the whole experiment
  beside it at every try. athina now says that the file is write-protected and
  offers Save As….
* When one dataset of an experiment could not be read (a bad disk, a copy that
  went wrong), the whole experiment did not open. File > Open Experiment… now
  opens the others, as a new experiment that asks for a name when it is saved,
  and lists what is missing. Browse, Load and Igor's .h5xp files leave out
  only the damaged image too, and name it.
* After a crash, athina offered an autosaved copy even when the experiment had
  been saved since (after Later, or on another computer), without saying so:
  recovering and saving it replaced the newer work. The question gives both
  times now, and names the computer when the copy was made on another one.
* When athina was stopped in the middle of saving (Force Quit, a power cut), a
  hidden file as large as the experiment stayed beside it for good. The next
  save of the experiment removes such files once they are a day old.
* Export graphics said "Exported figure.pdf" for a PDF or SVG file that was
  cut off because the disk or your quota was full, and the older figure of
  that name was lost, in every format. The figure is now written whole, or
  athina says why it could not be and leaves the older file as it was.
* When File > Export > Image/stack… failed in the middle (a full disk, a
  network drive that went away), the file exported earlier under that name was
  lost. It stays as it was now, and no half-written file is left.
* In Export > Image/stack and Export graphics, a name typed over the whole
  path put the file into the folder athina was started from (the app's own
  folder, or an error on the Mac), and later exports went there too. It goes
  to the folder the dialog offered now; the status bar names the folder when
  it is another.
* Peak fitting offered its CSV file a name with a "|" in it, which Windows
  refuses. For data from HDF5 files, which are named scan.h5:/entry/data, the
  tables of Peak fitting, Sum rules, Particle analysis, Angle histogram and
  Arrow map were all offered the last part of that name only. They get the
  whole name now, in the folder of your last export, and a table that cannot
  be written, because it is open in Excel or its folder is gone, says so
  instead of "Unexpected error".
* athina did not start ("Unexpected error") when the last folder of the Import
  window could no longer be opened, a beamtime folder or a server that was out
  of reach. In the same way Export > Image/stack, Graphics and Profile as TXT
  opened no dialog, and Open Recent stayed empty. athina now starts elsewhere
  and still remembers these folders; Open Recent forgets only experiments that
  were deleted.
* In an experiment made on Windows and opened on a Mac (or the other way
  round), new profiles and other results recorded a source file that never
  existed, such as "/C:\data\scan.tif". They record the file as the dataset
  does now.
* On Windows, "pyathina cli import" with its output sent to a file ended with
  an error after it had saved the import, when a dataset's name held a letter
  the computer's code page lacks (Δ, σ); "cli list" stopped at such a name.
* On Linux, Save image in the Plane profile window wrote a PNG file without an
  ending for a name with a dot in it (Co_778.9eV), also when TIFF or JPEG was
  chosen.

Files that are cut off, damaged or still being written:

* A TIFF stack that was cut off (a copy that stopped, a full disk, a file
  still being written) loaded as its first image alone, without a word. The
  images that are whole load now, and the status bar says how many of them are
  in the file; a stack made of several files refuses such a file and names it.
* HDF5 files of a scan that was stopped, or still runs, gave zeros for every
  image that was never recorded, and the transmission map of a ptychography
  scan took such points for zero counts. They are left out now, and the status
  bar says how many images are in the file. In a stack of several files with
  numbered layers such a file is refused unless it is the last, as every image
  after it would move up. The status bar also names the files a beamline's
  master file needs that are not there: their images were zeros, or missing,
  without a word.
* An STXM energy stack (.hdr) with one image missing, as when OneDrive has not
  brought all files yet, loaded only the images before it, without a word. All
  that are there load now, at their own energies, and the status bar names the
  missing one. A scan that still runs loads too while its newest image is
  being written: that image is left out, and athina says so.
* When one of many files could not be read (one still being written at the
  beamline, say), Load added none of them, and the message did not say which
  file it was. The others load now, and the status bar names the bad one and
  why; Load as stack, Load files by name and Load ID… name it in their
  message.
* A text spectrum that was still being written, or cut off in copying, could
  load with a wrong last value (0.7 for 0.786), without a word. When the last
  line of a file has no end, the status bar says that it may be cut off.
* Loading a SoftiMAX ptychography scan whose detector file was still being
  written, or only partly copied, said that this file was not in the folder.
  It says what is the matter now.
* Igor waves (.ibw, .pxp) whose header is damaged could take gigabytes of
  memory; they are refused at once. A packed experiment that was only partly
  copied opened without a word about the waves that are missing.
* The file list of the **Import** window showed the computer's top level
  instead of a folder that had only just been made while athina was still
  listing the one above it (at the start, or on a slow drive), and **Select
  all** chose that.

While athina works in the background:

* When a drift correction or an XMLD fit ended while the experiment was being
  saved, the corrected stack or the new maps were not in the file, but athina
  showed no unsaved changes and closed without asking: the result was lost. It
  now says that changes made while saving are not saved yet, and asks.
* While a name was typed in its row of the Data Browser, the end of a drift
  correction, a fit or a load closed the field: half the name was stored, and
  the letters typed after it ran athina's one-key commands. A capital B
  restored the backup of the active image, which undid the drift correction
  that had just ended. The rows now wait until the name is typed.
* A number typed in Quantify, in the arrow map or in the energies of a
  reference fit just when a load, a fit or a drift correction ended was mixed
  with the old one: 16.42 typed over a σ of 0.2216 became 0.221642, 16 over a
  block of 4 pixels became 46. The same could happen to a slice typed in the
  Slice viewer and to a value typed in Edit data when their dataset changed.
  What is typed stays now.
* Two clicks on Auto drift while athina was busy with something else could end
  athina at once, with all unsaved work.
* When there was no memory for the result of a drift correction of all chunks,
  athina took it for still running: it could not be quit any more, New and
  Open were refused and autosave stopped. The same is mended for Robust PCA
  Background and for Save.
* Data and maps landed in the folder that was the current one when a download
  or a calculation in the background had ended, not in the one chosen when it
  was started: with the folder of the next sample chosen meanwhile, the images
  and maps of one sample were in the folder of another. An HDF5 file that
  OneDrive or iCloud kept online only was read with the import profile active
  after the download, so another dataset of the file could come in.
* A box that comes up when work in the background has ended, such as the
  question whether to apply implausible drift shifts, took the next key you
  typed somewhere else as its answer: Return threw the drift correction away.
  Keys do nothing in such a box until it has been on screen for a moment.
* The window that says an update is installed, or offers one at start, took
  the keyboard from where you were typing, and Return then pressed Restart now
  or Update. It comes up beside your work now, and Return presses nothing in
  it.
* session.save() in a Jupyter notebook, while you moved a dataset into a new
  folder, could write an experiment that athina could not open ("missing
  parent folder"). A notebook that scaled the axes of an image twice could
  leave what was drawn in a second window of the image at a wrong place.
* Quitting while an update was being installed or while a cell was running in
  the Jupyter kernel lost them without asking; it asks now, as for other work
  in the background. New, Open and Revert ask while a cell is running: what it
  adds from then on goes into the other experiment.
* With the right-click menu of the Data Browser open while a load or a fit
  ended, the entry chosen worked on the new dataset instead of the one that
  was clicked.
* XMLD maps that could not be saved when a fit ended (no memory) left some of
  the maps, no message, and a task that "ran" for good; athina says so now.
  The bar of drift correction no longer says "Aligning..." after Cancel in the
  question about implausible shifts.

Windows that did not follow their data:

* An open Z-profile went on showing, and saving, the old values once a line
  was drawn on the same image and the data were processed; a t profile, and a
  line, plane or XPS profile after another line was begun, did the same. An
  open profile now always follows its image, on the area or line it was
  measured on until a new one is drawn, also after a space had hidden it or
  one of two windows of the image was closed.
* **Particle Analysis**, **Robust PCA Background** and **FFT Filtering** went
  on with the old values when their image was processed while they were open,
  and saved results of these as the image's: **Update**, **Run**, **Apply**
  and **Save** take the values it has now. **Peak fitting**, **Baseline** and
  **Background** keep the curve they were opened on, as a fit needs it, and
  now say so when its dataset was changed since, also in the record of what
  they save.
* With "Use ROI" ticked, Drift took the whole image without a word when a line
  had been drawn since (for a plane profile, say): it takes the rectangle off
  the image. The ticks now go with the rectangle, and Drift and Auto drift
  stop and say so when the box is ticked and the image shows no rectangle.
* One spectrum dragged into or out of a folder of the Data Browser was not
  noticed by the sets of spectra: Apply to all and Fit all went on with the
  folder as it was before. The row of a single dataset that is moved now also
  stands in its place at once.
* With complex data, an open Z-profile or plane profile stayed of the part
  shown before (the magnitude, say) when Show as was changed, beside a line
  profile of the new one; all of them now follow at once.
* An open t profile went on showing, and saving, the old values after all
  chunks of its dataset but one had been removed. It closes then, and the
  status bar says why.
* With a line, plane or XPS profile open and its line hidden by a circle or
  another area, a new Width was shown in the box and not used until the next
  layer, and Reverse did nothing.
* Show metadata went on showing the axes, operations and note of when its
  window was opened, also when it was asked for again: the window now follows
  the dataset. A note that is being typed in it is kept.
* A Z or line profile measured in a second space went on belonging to the
  space of the image before: it stood beside the wrong image there, and was
  missing beside its own. It now moves to the space it is opened in, as every
  window. Windows opened while Spaces shows the orphans are no longer gone
  when the experiment is opened again.
* A line or plane profile measured in the second window of an image came back
  on the first one when the experiment was opened, and followed the layer
  shown there.
* After a saved plane profile was processed, a second mark lay on its image,
  of its backup, and stayed there with On image off; Saved profiles listed the
  backup too.
* With a Z-profile open, athina asked to save the experiment after nothing but
  a click on the image, or right after Open. Such a click also no longer takes
  back the zoom of the Z-profile's graph.
* The window of the Z profile was titled "Z profile (summed ROI intensity)"
  also when it showed the mean. It says **Z profile (mean)** or **Z profile
  (sum)** now, as the **Window** menu does, and follows a change.
* After Drift had run with Whole pixels ticked, Allow rotation, Allow scale
  and Allow skew could be ticked, without any effect, until another image came
  to the front.
* The Spaces panel went on naming a window that was closed as the top window,
  and counting it among the orphans; a renamed one kept its old name there.
* An experiment saved while the space of its active image was not shown came
  back with another image active, and athina wanted to save it at once.

Experiments and settings of older versions:

* **Presets > Restore saved parameters** in an XPS profile window: parameters
  that an older athina had saved on a stack whose layers have their own start
  voltage (STV) or photon energy brought back those of the first layer, for
  every layer, so the energies were off by the difference. The values recorded
  for the layer shown are used again.
* **Peak fitting**: a template of your own that an older athina had saved on a
  spectrum over kinetic energy (an axis named ``KE``, say) set the **Axis**
  back to Binding energy, without a word: the Shirley background came from the
  wrong side and the areas were wrong, of a weak line beside a strong one by a
  factor of two. The axis stays what its name says now.
* **Apply saved** drift correction from a stack that an older athina had drift
  corrected and then flipped (**Flip stack**) moved each layer by the shift of
  another one; after **Remove image(s)** it was refused as having another
  number of layers. Each layer gets its own shift now.
* **Repeat Processing...**: a **Rotate image...** step that an older athina
  (until 1.33) had made on an image with one axis running from high to low was
  repeated the other way round, so the two images did not match. It is
  repeated the way the first image was turned, and the list says so. A
  **Rotate by FoVRot** of such an image was wrong at the time; it is not
  repeated, and its tooltip says why.
* **Repeat Processing...**: a **Gaussian** filter that an older athina (until
  1.14.1) had made was repeated with another width, without a word, so an
  image and its partner were smoothed differently. It is repeated as it was
  made. For **Flatten background** with the Gaussian, made by athina 1.26 or
  older, the list says that the width may differ.
* New image windows opened with **Lock** ticked, in grey and without
  histogram, whatever **Preferences > Display** said, when **Grab default**
  had been used in athina 1.16.1 or older: the contrast of the first layer
  stayed for all layers. They open as the Preferences say again.

Names, numbers and units of other languages and programs:

* Text files (spectra, and the references of the STXM fit) with numbers as
  spreadsheets show them were read wrong: ``1.600`` beside ``708,0`` as 1.6,
  Excel's ``"1,200.0"`` as two columns, and rows with ``1 600,0`` or a real
  minus sign (as Numbers writes it in Swedish) were left out, so an edge could
  be missing. They are read right now: ``1.600`` is 1600 where the other
  numbers of its column say so, and the status bar says how it was read. A
  column name with a comma in quotes no longer costs all columns their names
  and units.
* Reference spectra of the STXM fit and the I₀ of **Spectral PCA**: files of
  Windows programs lost rows with ``1 600,0``, or their first row when the
  file began with a byte order mark without column names; Excel's "Unicode
  text" was refused.
* Spectra on an axis named in German, Swedish or Greek (**Bindungsenergie**,
  **Kinetisk energi**…), or **B.E.** or **K.E.**, are known as binding,
  kinetic or photon energy, as those with English names are. **Background…**
  had integrated a Tougaard background of such binding energies from the wrong
  side, which changed the area of the lines.
* Results named after phases such as α-Fe2O3 and γ-Fe2O3 lost the Greek
  letter: the maps of the STXM reference fit, the curves of **Save fit** and
  those of the 1D operations could not be told apart. They keep it now, as
  letters like å and ö. The columns µ+ and µ− (or I+ and I-) of a text file
  load as ``<file>_µ_plus`` and ``<file>_µ_minus``.
* **Load files by name…** and **Load ID…** missed files with å, ö, é or ώ in
  their name that had been renamed on a Mac (it stores such letters in two
  parts): a stack could load without some of its layers. Datasets named after
  such files were not found by the Data Browser's filter or in the console,
  and could be there twice under what looked like one name.
* In the console two datasets such as **XAS mu+** and **XAS mu-** had one
  short name, ``XAS_mu``, which was always the first. The second is now
  ``XAS_mu__2``; ``ls`` lists the short names, and they stay the same while
  athina is open.
* Names with ``<``, ``>`` or ``&``, such as **T<TN** or **<I> 300 K**, are
  shown whole in the titles, legends and axes of graphs, in the panels and in
  questions such as that of **Average and Delete Stack**. A name with ``<``
  was cut there or left out.
* **Copy table** of Atomic % writes numbers from 1000 on without a comma: in a
  Swedish, German or Greek spreadsheet the area 18,519 became 18.519. Typed
  with the thousands apart (1.234,5 or 1,234.5), a number is read right in the
  cells of Atomic % and of **Edit data**.
* **Custom coefficients** of the smoothing, and the angles listed for an XMLD
  fit, take decimal commas when semicolons stand between the numbers (``0,5;
  1; 0,5``). These had been read as five numbers.
* The fields of **Set dataset scaling** and of the color wheel, and the slice
  value of the Slice viewer, take a decimal comma (``0,05``), as the number
  boxes do.
* A unit typed on a Greek keyboard (μm) or as **um** is the same as the µm of
  a file for **Apply View**, saved ROIs, the drift reference, linked views,
  **Load as stack** and the lengths of lines: they had been refused, and a
  slanted line was measured in pixels.
* **⌘C** on a cell of **Edit data** copies its whole value (1234567.875). It
  copied the seven digits shown (1234568), which were then stored where they
  were pasted.
* On Linux an experiment with a dataset from a file whose name is not UTF-8
  (from an old disk) could not be saved at all, even after renaming the
  dataset. It can now; the letter that cannot be read is � in the name.
* In the console ``date()`` and ``time()`` give English names and **AM** or
  **PM** on every computer, as Igor's own examples expect. On a German
  computer the time had neither.
* Names with ``&`` are whole in the menus **Curves**, **Templates** (Peak
  fitting) and those of saved spectra and masks: **XAS&XMCD** was shown as
  XASXMCD.
* In the console a range with decimal commas, as in ``WaveStats/R=(0,5,2,5)``,
  is an error. It gave the statistics of one point.
* **Undo** in the console, of a line that changed a wave and then killed it,
  brought the wave back changed.

Keys and dialogs:

* **Return** closed five dialogs as **Cancel** does, so a value typed and
  confirmed with it did nothing: **Calibrate energy…**, **Convert Angles to
  k…**, **Second Derivative and Curvature…**, **Fit maps…** and **Moment
  maps…**. In **Clean Up Experiment…** it ticked all datasets again, also
  those unticked to be kept; it presses **Proceed** now, which asks first. In
  the search field of **Show metadata** it saved the note.
* Letters typed over a cell of **Edit data** (``nan``), into an open list or
  menu, or to jump to a file in the **Import** window ran the one-letter
  commands: they averaged the image in front, or opened **Remove Background**.
  They go where they are typed now.
* In **HDF5 Import Profile** the **Preview** said that an axis was used when
  its path held a map of positions or text; loaded, the axis was numbered. It
  says so now.
* The numbers in the table of **Particle Analysis** could be typed over,
  without any effect on **Save map** or **Export CSV**. They are to be read
  now; ⌘C copies a cell as before.

Speed and memory:

* The memory of closed images, and of an experiment closed by New or Open, is
  given back at once. It stayed taken for many minutes of work, and for good
  while athina was idle, so a few large stacks one after the other could fill
  the computer.
* After New or Open the profile windows, the console and the notebooks of the
  experiment before stayed in memory, unseen, and so did the XPS profile
  window of every image closed: athina grew over the day, and changing between
  light and dark took longer and longer.
* Every Calculate, Second Derivative, Convert Angles to k, Domain Polar Plot,
  Combine as Complex and every dialog of the Data menu, cancelled or not, kept
  its stacks, or the whole experiment, in memory until athina was quit, also
  after they were removed or another experiment was opened.
* The console's Undo kept ten copies of a wave, whatever its size, and one
  more for every pass of a loop: a loop over a stack of 1 GB could fill the
  computer. It keeps one per command line now, and fewer than ten lines when
  their waves take more than a quarter of the computer's memory. The copies of
  a dataset removed in the Data Browser go with it.
* A loop in the console that makes many waves froze athina, as the Data
  Browser was made anew after each one: 400 waves took 12 s, and a minute
  beside 900 datasets. It is refreshed once now, at the end of the line.
* Appending many profiles to a graph froze athina: 200 curves took 19 s, 400
  two minutes, as the legend was made anew after each of them. It takes a
  second now, and so does removing their datasets.
* Auto drift searches for its regions in the background, with a progress
  window and Cancel. athina stood still during it: 7 s for images of 1024 x
  1024 pixels, 26 s for 2048 x 2048.
* Window > Background Tasks scrolls and shows the newest task on top. After
  some twenty tasks it was taller than the screen, and the running one below
  its edge.
* On a small screen, such as a laptop's at 150 %, the Data Browser opened
  taller than the screen, with the status bar below the edge. It opens no
  taller than there is room now.
* A fit in **Peak fitting** with a Doniach–Šunjić line that does not suit the
  curve could freeze the window for minutes. It takes seconds now.

1.50.0 — 22 December 2026
-------------------------

Changed
~~~~~~~

* **athina's icon** has the name under the owl. The windows, the Dock and the
  taskbar show it when athina is started with ``pyathina``. The standalone
  apps have it once they are downloaded again: an update from inside athina
  leaves the app's own icon as it was.

Fixed
~~~~~

Quitting athina with ⌘Q, from the Dock or by logging out:

* With the Operations Panel open, ⌘Q often only hid the panel and athina
  stayed open. One ⌘Q is enough now.
* Windows could close before athina asked whether to save. After **Cancel**
  image windows were gone; after **Save** the experiment could lack image
  windows, the drawing of a second window of an image, or a transient stack.
  A running PCA was cancelled. athina now asks first, with everything still
  open.
* When the main window was closed while the color dialog of a histogram was
  open, athina went on running with that dialog alone.
* After **Cancel**, tables of **Edit data** stay open too, also at New and
  Open.
* athina asks before it quits while files are still being downloaded from a
  cloud drive, as it does for other work in the background.

Files that a cloud drive such as OneDrive keeps online only are downloaded in
the background before athina reads them. Some were read too early, or not
looked at again when they had arrived:

* A single file dropped on the Data Browser froze athina until it was
  downloaded. It is fetched in the background now, as two or more files
  already were. A file that may be an athina experiment (.h5, .hdf5) shows
  the progress and **Cancel**, as **Open** does, then asks as before whether
  to open the experiment or browse its datasets.
* A folder of STXM scans froze athina in the same way while it read the
  headers, and so did the sample file of the HDF5 import profile, which now
  shows the progress and **Cancel** too.
* What loaded could depend on where the files were: a text file (.dat) among
  the images stopped **Load ID...** and **Load files by name** with an
  error, and a folder of STXM scans with such a file beside them gave the
  text file only, without a word about the scans. A load now looks into the
  files again when they have arrived, and gives what it would give if they
  had been on the computer.

1.42.13 — 22 December 2026
--------------------------

Fixed
~~~~~

A ninth search for bugs, along the lines of athina that its tests never ran
and along the manual's own promises, tried one by one. Each fault was proved
by running it and checked against an independent answer; each fix has a test
that failed before it.

Your files and your data:

* In the Python console and Jupyter, session.save() wrote the experiment
  over an imported text spectrum, or over a file of a stack loaded from
  several files, and the raw data were gone. It now refuses every file the
  data came from, as File > Save as does, also when the images a stack or an
  XMC(L)D was made of have been removed (stacks made from this version on);
  both also notice such a file when its name is typed in another case.
* **Edit data** on 4D data: after **Remove chunks** or **Swap z ↔ t**,
  **Apply** in a table opened before could write a whole chunk over another
  one; it is refused now, and the typed values stay in the table. Choosing
  **Edit data...** while the table of another chunk was open brought that
  table back, so the value typed went into a chunk that was not shown: the
  chunk shown opens now, after a question when typed values wait.
* **Unpack to source** of a stack that held a layer of a backup wrote over
  the backup, which was then no backup any more and could not be restored;
  it is refused now.
* Avg+del on a stack that drift correction was still working on averaged the
  uncorrected layers, deleted the stack and lost the correction, and athina
  said "Drift correction finished". It now asks to wait; removing another
  dataset meanwhile no longer switches the processing buttons on again.
* Avg+del dropped values typed in Edit data and not yet applied, without a
  word: the average was of the old values. Its question now says so.
* A dataset or folder note that was typed but not yet stored with Save note
  was lost without a question at New, Open and Quit, also after Save
  Experiment. Saving the experiment now stores it, as it does the text of an
  open notebook, and athina asks about it as about other unsaved changes.
* A dataset with a backup could not be renamed, so a transient stack that
  had been filtered or drift corrected could not be kept by renaming it, as
  the manual says, and went with its window. The backup (<name>_undo) is now
  renamed along with its dataset, and Restore from backup works after.
* Edit data kept the old axis values in its row and column titles after
  SetScale, Set scaling or an energy calibration. And when the dataset had
  changed while a typed value waited, Revert showed numbers the dataset no
  longer held.
* **Peak fitting**, **Fit all with this model**: **Stop** before the
  spectrum shown was reached put its older fit in place of the model on
  screen (a peak added since was gone). The model stays now.
* The mark of unsaved changes in the title bar stayed off after a dataset
  note, moving a dataset, Save view, renaming a space, typing in a notebook,
  and changing the layer, zoom, levels or colormap of an image, although
  closing athina asked to save.
* Right after the start, with nothing done, File > Open Experiment…, New and
  Quit asked to save changes to "this new experiment".
* File > Open Experiment… of an Igor experiment (.pxp, .h5xp) that OneDrive
  or iCloud keeps online only froze athina until it was downloaded. It now
  shows the progress window with Cancel first.
* A folder of DAT files loaded as a stack keeps the file name of every layer
  when a file holds several images: the layers were called scan[0], scan[1]…
  instead, as were the names made from them.
* Set active in the HDF5 import profile dialog saves and uses the profile as
  the form shows it: after a correction to a saved profile, Import went on
  with the old paths.
* In the HDF5 import profile dialog a deleted profile no longer comes back
  when the dialog is closed with OK, and a double-click in the file
  structure puts the path into the path field the cursor is in (it always
  became a row of the metadata).

Spectra and fits:

* Peak fitting: a template, or **Fit all with this model**, on a spectrum
  about four times brighter (or more) than the one the model was made on put
  lines where there are none, sometimes without a word. Such a spectrum is
  now also fitted from its own heights, and the better fit is kept. Look at
  the fit all the same when intensities differ by a hundred.
* Spectra on an axis named **BE**, **E_B**, **KE**, **Ekin** or the like
  (the column ``BE/eV`` of a text file, say) were taken for the other kind
  of energy: **Background > Tougaard** integrated a ``BE`` axis from the
  wrong side, **Calibrate energy…** and **Peak fitting** took ``KE`` for
  binding energy, and **Background…** was missing from **Process ▾**. These
  names count as "Binding energy" and "Kinetic energy" now.
* Saved profiles dropped onto a graph in another unit (nm on a graph in µm,
  meV on one in eV) are now drawn at their place on its axis, and Normalise
  to profile and Calculate from expression use them there; they kept their
  bare numbers, so w1 / w2 gave wildly wrong values. Units of different
  kinds (µm and eV) are refused in w1 / w2; a curve without a unit is taken
  by its numbers, as before, and the status bar says so.
* Presets > Restore saved parameters, XPS profiles from saved settings and
  Compare now take the line or area to the same place on an image in another
  unit (µm and nm), and say so where that is not possible (µm and pixels);
  they used the bare numbers, so a curve came from a few pixels near the
  corner. Compare's energies are converted too (keV and eV). Parameters
  saved before have no unit and are used as before.
* Compare in the z, line and XPS profile windows went on showing the old
  values of its dataset after that changed, and w1/w2 in Custom calculation
  was worked out with them; the curve now follows. Compare also took the
  mean or the sum that the Profilers panel said, even when the curve on the
  graph was made with the other one.
* Choosing Mean value or Summed ROI intensity in the Profilers panel did not
  change the open z-profile until its area moved, while its Compare curve
  could already be of the other kind; both, and an open t profile, now
  change at once.
* In a line profile's window, Scale or Calibrate pressed while Reciprocal
  was on made direct and reciprocal distances change places (200 nm was
  shown as 0.005 and the other way round), and Calibrate offered the
  reciprocal of the distance.
* XPS profile: after Set XPS scale every layer kept the start voltage and
  photon energy of the first, so the energy axis of the others was wrong;
  STV and hv now follow the layer shown when its own values are recorded,
  and a value you type stays for every layer. Presets > Restore saved
  parameters on the same image no longer replaces an STV you had typed.
* Set scale in a z-profile window showed steps below 1e-9 (a delay in
  seconds, say) as 0, and OK then put every point at 0.
* **Tougaard** backgrounds (**Background...** and **Tougaard (data)** in
  **Peak fitting** and **Fit maps**) on an energy axis in keV took C = 1643
  eV² as keV², which gave another background and other peak areas than the
  same spectrum in eV. Both give the same now. In **Baseline > Manual**, the
  **XAS L2,3** steps on a keV axis start 13 eV apart, not 13 keV.
* **Quantify**: the areas of a line fitted on an energy axis in keV were
  added to those in eV as they were, 1000 times too small (C 1s in keV
  beside O 1s in eV came to 0.1 %). All areas are in eV there now, also
  those of fits saved before.
* **Baseline**, Manual: dragging the range of **Fit and subtract selected x
  range** after **Fit** kept the fit of the range before, and **Subtract**
  saved that one. The fit is dropped now, as it is when a mask moves: press
  **Fit** again.
* **Baseline**: ticking **Fit and subtract selected x range**, adding,
  moving or clearing a mask, or choosing how masks are used placed all nodes
  automatically again, also those dragged or added by hand, and on the
  Manual tab the mask box put the automatic nodes in place of the line
  drawn. Nodes changed by hand stay now, until **Auto nodes**, **Reset** or
  another number of nodes is chosen.
* **Baseline**: with **Add node** still pressed on the Nodes tab, any click
  on the graph on the Manual tab put the nodes back at the ends of the data
  and dropped the fit, so **Subtract** took a line that was not fitted;
  Shift-click removed a node there. Clicks add and remove nodes on the
  **Nodes** tab only.
* **Baseline** on log axes (right-click > **Plot Options > Transforms**): a
  node clicked or dragged at 100 went in at 2, its logarithm, and the
  handles, the range and the masks stayed at the linear values, away from
  the curve. They follow the axes now, and turning **Log X** or **Log Y** on
  or off changes nothing in the baseline.
* **Set Dataset Scaling** refused an axis from a negative value to 0 (−50 to
  0 with 1024 points, or energies from −5 to 0 eV) as "inconsistent", also
  when only the unit of another axis was changed. The step it calculates
  itself is accepted now.
* **Fit maps**: with components named A, A and A (2), the maps of one were
  lost: the second A was given the third's name. Every component keeps its
  maps now, and components named in Greek letters (α, β) keep their names in
  the maps, which were all saved as "area", "area_0".
* **1D operations**: an expression of w1 alone (``2*w1``) could not be made
  on every spectrum of a set (**Apply to all**) when another curve was on
  the graph, though it did not use it. It can now.
* Peak fitting: the first **+ Peak** or **+ Element…** overwrote an Offset,
  Slope or Shirley k that was typed and fixed; it stays now.
* Peak fitting: **+ Element…** put a line whose energy lies outside the fit
  range on the tallest peak without a word; the text under the graph now
  says so, with the energy of the table.
* Peak fitting: ticking **Doublet** on a kinetic-energy axis put the partner
  on the wrong side of the line, and on an axis in keV 1 keV away; it starts
  1 eV toward higher binding energy.
* Peak fitting: with a set, the heading over the controls kept the name of
  the first spectrum.
* t profile window: the Trace calcs of the graph's marquee menu did nothing
  and a saved profile dropped on the graph was ignored; after closing the
  window, 1D Data Processing went on working on it.
* With Saved profiles open, Save in a live profile window brought Saved
  profiles to the front and made its first curve the target, so the next
  Normalize or Smooth worked on another curve; it also went back to its
  first graph, first curve and first layer at every save.
* The Saved profiles window went on drawing the old curves, image and names
  after a dataset was changed or renamed, while its operations took the new
  values.
* Saved profiles of a 4D image left its t profiles out: with no other saved
  profile the window had the image and no graph.
* z-profile window: a profile dropped on the graph, or the Compare curve,
  with energies outside those of the profile was cut off or not shown at
  all.
* XPS profile with Dispersion on: on a logarithmic energy axis the marker
  stood far off the spectrum, squeezed it into a line and pointed at the
  wrong place of the image.
* With Compare on, the Curves menu and Style gave the added curves a number
  one too low: "w2" there was w3 in the legend and in Custom calculation.
* Curve style: Save default in a z-profile window made every new curve
  black, saved profiles too; Reset did not bring a curve's color back once
  the Style panel had been closed; and the style of a line profile's curve
  was lost at Save and Open. A default saved so before keeps its black until
  Preferences > Plots > Curve is set back to Text color.
* Compare in a profile window says in the status bar when there is no
  dataset at the path typed, or when it is a curve (drop that onto the
  graph); nothing appeared and nothing was said.
* After Rotate axes, or when the area is dragged off the image, an open
  z-profile or t profile no longer goes on showing (and saving) its old
  curve: it is empty until the area is on the image again, as a line profile
  is.
* On an energy axis in meV, Peak fitting (+ Element…, Doublet, Fit maps),
  Calibrate, Quantify, Sum rules, the Tougaard background and Baseline took
  the energies as eV. They are converted now, as keV was, and so are the
  energies of an I₀ spectrum or stack in meV.
* Fit maps with free widths (or positions far from the fit) went wrong in
  pixels ten or more times brighter than the fitted spectrum: an area of 0
  or a line at the edge of its window. Such pixels are now also started from
  their own heights.

Images and stacks:

* In Set scale…, Scale bar… and Clean Up Experiment… a typed 3,67 became 367
  (0,5 µm a scale bar of 5 µm), and an "Unexpected error" box could appear
  when they opened. They take the comma as the decimal point now, as every
  other box, and an exponent (2e-5 became 25).
* 3.5 or 3,5 typed in a box for whole numbers became 35; 2e12 in a box that
  ends at 1000 became 20, and 1.25e2 in a box with three decimals 1.25. Such
  a number is now refused: the number from before comes back, and the button
  pressed (or Return) waits for another press. 1,234.5 and 1.234,5 pasted
  into a number box are 1234.5.
* Images selected in the Data Browser with Shift from the last to the first
  went into Make stack and Combine into 4D with the last one first, and
  copies just made (⌘D) were selected with the last one first. A Shift range
  of three or more, ⌘A and copies now come in the list's order; images
  ⌘-clicked one by one keep the order of the clicks. Of two images picked
  with Shift, the one clicked first stays first, so the sign of an XMC(L)D
  is what it was.
* **Append** and **Insert** into a stack whose layers are only numbered (no
  energies) gave the new layers the number 0 again (0, 1, 2, 0), so a
  Z-profile drew them back at the start; the layers are now numbered on.
* Operations > STXM: after layers were appended to the target stack,
  **Shown** set the old last layer instead of the layer shown, and the
  element map was made with it.
* **Combine into 4D…** took stacks with other axis units (nm beside µm, keV
  beside eV) and gave them the first one's axes without a word; they are
  refused now, as **Make stack** refuses them. When only the axis values
  differ, the status bar says whose were taken. Two spellings of one unit
  (µm and um) are the same, here and in Make stack and Insert.
* Threshold, Domain segmentation and Particle analysis take a manual
  threshold of any size: for an image of small values (currents in A, 1e-11)
  the box turned the typed number, and the one Particle analysis starts
  Manual with, into 0, and the mask took every pixel. The box now keeps the
  number as typed, 3e-11 too.
* Threshold, Remove background and Domain segmentation work on a stack with
  an empty layer (one without values, as the XMCD of two zero images): that
  layer stays empty and the status line names it. One such layer made them
  refuse the whole stack.
* Drift correction with Use ROI ticked and the ROI wholly off the image says
  "The ROI does not overlap the image." and does nothing; it used the whole
  image without saying so.
* Drift correction with a ROI that covers only one row or column of pixels
  used the whole image without saying so. It now asks for a larger ROI.
* Fit XMLD map takes Pi, as Igor writes it, in the constraints and the
  initial K2 values too: with K2 > -Pi/2 the fit did not start, and nothing
  said why.
* Fit XMLD map fits formulas that divide by a parameter, 2*pi/K2 or 2*pi/K3
  say: the parameters start at 0, and the fit stopped with "float division
  by zero" or left every pixel unfitted.
* The results of XMC(L)D (also Combinations, Split stack, Random sample and
  the interactive windows), Calculate and Segment came without the scale bar
  and the color wheel drawn on their source (w1). They keep them now, as
  every other operation's result.
* In Interactive XMC(L)D, the image of Show sum stayed w1 + w2 when the
  factor f was changed. It is w1 + f·w2 now, what the XMCD divides by.
* A result saved in Interactive XMC(L)D after the warp window was closed was
  recorded with the warp "not enabled", though w2 was warped. The record
  says now whether w2 was warped.
* The Angle histogram's series with one rose per selected dataset counted a
  map in radians among maps in degrees (or the other way round) in the unit
  of the active image: every pixel of it landed near 0°. Each map is now
  read in the unit it names.
* Opening a saved class map in RGB composite after one of its maps was
  removed showed another dataset of the same name in its place, with other
  classes and areas. The window now takes only a map that gives the saved
  classes, and says which map it did not find.
* In the Arrow map, Offset x and y and the status 'Off the grid: ...' named
  the wrong side on an image whose x or y axis runs from high to low. They
  now count from the top-left corner of the image as shown; the arrows of
  saved arrow maps stay where they are.
* File > Export > Image/stack as PNG, JPEG, GIF, PDF or WebP, and the
  preview in the Data Browser, showed an image upside down or mirrored when
  its y or x axis runs from high to low. They now show it as its window
  does; TIFF files keep the stored order with the coordinates.
* ROI Draw > Polygon kept the last corner twice when it was set by a double
  click: dragging that corner left the old one behind, and Statistics and
  Z-profiles took a crossed shape. The polygon now has the corners you
  clicked.
* STXM: **Calculate OD** took an I₀ spectrum or stack with energies in keV,
  on a stack in eV, in the order of its values: one recorded the other way
  round gave a wrong OD. The energies are now compared, as they are within
  one unit.
* STXM: how many values have no OD (**Calculate OD**) was never seen:
  'Operations target: …' took its place in the status bar at once, as it did
  with the messages of other tools that open their result.
* Save Layer… on 4D data saved the layer of the chunk shown also with All
  chunks on; it now saves that layer of every chunk, as the other stack
  tools do.
* Extract to folder on 4D data with All chunks on took only the chunk shown.
  It now makes an image of each layer of every chunk (name_t001_extract_4);
  Cancel leaves nothing behind.
* A saved graph of an image that was calibrated afterwards (Set dataset
  scaling, SetScale) opened on an empty part of the axes, and Put back saved
  drawing put the drawing off the image. Graphs saved from this version on
  follow the calibration, as open windows do.
* Two linked image windows stayed linked when one image was given other
  units (µm to nm), and the other window went blank. They are now unlinked,
  and the status bar says so.
* ``python -m pyathina.batch_align --auto-roi`` left out the registration
  method and ``--allow-rotation``, ``--allow-scale`` and ``--allow-skew``
  without a word (the manual's own example too); it refuses them now. **Auto
  drift** with **Registration** or **Feature** chosen says in the status bar
  that it uses **Correlation**.
* ``python -m pyathina.batch_align`` aligned every frame and only then found
  that a folder to save in does not exist, and used the whole image, without
  a word, when ``--roi`` lay outside it; both are refused before the run.
* python -m pyathina.batch_align left out --allow-rotation, --allow-scale
  and --allow-skew without a word when the method was correlation or
  phase_correlation. It now says so and stops before the run.

Windows:

* With a distance measured on one image and another image in front, Mark
  distance saved "D = 0" at the corner of the image in front, Set scale… and
  Distance (off) acted on the wrong image, and the Reciprocal space tick
  said something else than the report. The Measure controls now show and
  change the measurement of the window in front, and each window keeps its
  own. Mark angle no longer saves an angle when only Distance is on. Right
  after a plane profile was opened, Set scale… and Reciprocal space replaced
  the angle just measured by an empty distance.
* Preferences > Display > Contrast range "Full intensity range" was not used
  for the image a new window opened with: it showed mean ± 3σ until another
  layer was chosen or Auto was pressed.
* Preferences > Plots > Line profile width did nothing for line, plane and
  XPS profiles once one had been opened in the session, and the first plane
  profile always sampled 1 px.
* Contrast levels typed one after the other: a low level above the present
  high one jumped back without a word, so 100 and then 200 gave 0 to 200. It
  stays in its field now and counts once the high level is typed. A comma is
  the decimal point in these fields too.
* In image windows and the plane profile, clicking into H low or H high and
  out again rounded the contrast levels to the digits shown. They stay as
  they are now.
* After Copy to drawing layer in the Arrow map dialog, Edit > Undo was
  greyed out and ⌘Z did nothing (or took back a zoom made before) unless the
  drawing tools were open. Undo now takes the copied arrows back from the
  image or the Arrow map dialog, and Redo puts them back.
* When the Mac or Preferences switched between light and dark, graphs that
  were open kept their black (or pale) data on the new background: the
  points of Peak fitting, the curves of Sum rules and profile windows, the
  labels of the Angle histogram, the Reference fit's ROI and the names in
  legends. They now change with the background; colours you chose stay.
* Slice viewer, Same contrast in all: a click into H low or H high and out
  again, with nothing typed, stopped the automatic contrast, and a layer
  with larger values came up saturated. Only levels you type are kept now.
* Slice viewer > Export graphics wrote a PNG for a name without an ending
  although TIFF or JPEG was chosen, and refused a name with a dot such as
  my.scan. It now adds the ending of the chosen type; one you type wins.
* With Measure > Angle on, a Shift-drag on the third cursor drew a rectangle
  ROI, in place of the ROI there was, instead of moving the cursor. And on
  an image a few units wide (10 µm, say) Shift-drag could draw no ROI at all
  while the measuring cursors were shown.
* With an **Interactive XMC(L)D** or calculation window in front, Filter,
  Threshold, Edge detection and the background tools said "backup retained"
  although a preview has no backup, and **Rotate image…** opened a window
  that could not save; it now asks for the result to be saved first, as
  **Make copy** does.
* **Linked view** listed two windows of one image with the same text, and
  linked the last one whichever was chosen; a window's own title is shown
  now, and equal ones are numbered.
* A second key pressed in a cell of the keyboard shortcut editor made a
  shortcut of two strokes, which was saved and shown and never worked; it
  replaces the first key now.
* After an operation, the memory of a folder in the Data Browser and the
  sizes in Clean Up Experiment counted a dataset's original twice, once with
  the dataset and once with its backup, which are the same values. They are
  counted once.
* In a profile calibrated along x (Calibrate or Scale), Measure and Mark Δ
  called the height difference "Scaled Δy" though y was not scaled. It is
  "Δy" now. The manual's pages on profiles, display and export, and the XMLD
  map describe the present buttons and names again.
* The manual's page on operations said that Auto and µ±3σ use a visible ROI;
  they use the visible image area, or a marquee drawn while Hist is on.

The console and scripts:

* In the console, w[-1] = {99} overwrote the last point of the wave (and
  im[][-1] = {…} the last column) without a word; it is now refused, as
  w[-1] = 99 is. w[1.7] = {50} sets point 2, as w[1.7] = 50 does.
* In the console, wave[1] = 100 changed nothing and said nothing for a
  dataset called "wave" (or "silent", "sleep", "beep"), and gave an error
  for one called "average", "crop" or "bin". The points are set.
* In the console and with Make/Edit data > Rename, a wave could get the name
  of a variable (norm = counts/i0 then divided by the variable, without a
  word), and a variable the name of a wave or of one of athina's own names.
  Rename and MoveWave now refuse it, as Make and Variable do.
* In the console, MakeIndex rounded the point numbers of waves of more than
  16.7 million points, so IndexSort repeated some values and lost others. It
  also no longer turns a double-precision index wave into single precision.
* In the console, Undo of KillWaves or KillDataFolder put the waves back at
  the end of the list, so WaveList and a Concatenate of its waves then ran
  in another order. They return to their places.
* In the console, Concatenate with a list in a string, as WaveList gives it,
  did not find datasets with ":" in their names (HDF5 datasets such as
  scan.h5:/entry/data) nor names in quotes ("'my wave';w2;").
* Make/Edit data > Split wave ended in an error, with the base name it
  suggests, for a dataset whose name starts with a digit or holds a letter
  such as Å. Any name may be given now.
* Make/Edit data > Compose expression: Help opened the console guide with
  "Nothing matches"; Test approved variables and strings that Do It then
  refused ("needs a single number", "must be text"); and s[0,1] = "JE" for a
  string s ended in an error. All three work.
* In the console, y, z and t on the right side of image[indexWave] = … with
  a 1D index wave gave where the axis starts (a photon energy, for
  instance); they are 0, as in Igor.
* In the console, BinarySearch in a falling wave with equal neighbours gave
  the first of them; it gives the point whose next value is smaller, as in
  Igor.
* In the console, ModifyImage image#0, … and ModifyGraph
  cmplxMode(curve#0)=… ended in an error: the # was read as a comment.
* The records of datasets made in the console, by scripts and from the
  command line named the version of athina '0.4-dev' whatever it was.

1.42.12 — 22 December 2026
--------------------------

Fixed
~~~~~

An eighth search for bugs, the deepest so far: eight searches side by side (files and layouts, Undo and Restore, units and axes, peak fitting, drift and stack arithmetic, multivariate analysis, the Data Browser, band maps and the Slice viewer), each finding proved by running it and checked against an independent calculation, each fix tested before and after.

* Calibrate on an energy axis in keV added the shift in eV to the keV
  energies (+707 eV on 0.706 keV, a ruined axis): the dialog now shows the
  lines in eV and moves the axis by the shift in keV. Peak fitting's +
  Element… on a keV axis put a doublet's partner 13.1 keV away; the table's
  energies are converted to the axis's unit.
* Particle analysis on an uneven x or y axis gave every particle the area of
  the mean pixel (two particles of 6 × 6 pixels, 1.8 and 18 µm², both 10.1
  µm²); each particle sums its own pixels' areas.
* Stack selected images joined images whose x or y axes are in other units
  (µm and nm) under the first image's axes without a word; it refuses them,
  as Insert into stack does.
* FFT (⇧F) and FFT filtering labelled the frequencies of an image whose axes
  are scaled but have no unit as per pixel, although they were per axis
  unit; they now say 1/(x unit) there.
* Line and plane profiles of a band map (deg or 1/Å against eV) along a
  slanted line gave a distance mixing the two units, which changed with the
  unit of energy; such a line is now measured in pixels, "distance (px)", as
  in the Slice viewer.
* Image > Second Derivative and Curvature…: the preview drew a band map
  whose energies come in uneven steps (finer near E_F) as if they were even,
  so its bands stood at the wrong energies on the preview's axis. They now
  stand at their own energies.
* Slice viewer: on complex data with Average above 1, the value under the
  mouse was that of a single slice, not the magnitude of the averaged slices
  the picture shows. It now reads what the picture shows.
* Data > Convert Angles to k…: with all angles on one side of normal
  emission, the line "It reads" gave a k range narrower than that of the
  dataset the conversion then made. It now gives the result's range.
* Image > Second Derivative and Curvature…: for a curvature along the layers
  (an energy, for example), the preview could show the bands as lines of
  another width than the result had, most where the plane was dimmer than
  the rest of the map. The preview now shows what the result will have
  there.
* Image > Second Derivative and Curvature…: along an axis that holds one
  value twice (two layers at the same energy), the result had two slices
  without values and nothing said why. The dialog now says which value is
  there twice.
* Slice viewer: renaming its dataset in the Data Browser showed every view
  whole again, losing the zoom. The views now stay as they were.
* File > Export > Profile as TXT… now writes the units of the values next to
  the column name, so loading the file back keeps them (they came back
  empty; the axis units were already kept).
* A TIFF written by File > Export > Image/stack… now loads back with its
  energies, µm scales, units and notes; they were lost, and an image whose y
  axis ran downward came back upside down.
* A z-profile, line profile or plane profile window in a space that was not
  selected when the experiment was saved now comes back after Open, in its
  space, as image windows do; it was lost.
* After File > Open, a z-profile and a line profile drawn on a plane profile
  follow their dataset again: their area or line was not put back, so they
  kept the old values when the data changed, and Save in the profile window
  stored those.
* Saved profiles dropped onto a saved profile's graph now come back with the
  window after File > Open; the window came back with its own curve only.
* Restore from backup no longer throws away a locked display range: with
  Lock ticked, the levels stay as they were.
* The console's Undo of KillWaves, after a new dataset took the name, brings
  the backup back under the old dataset's new name (d_0_undo): Restore from
  backup works again, and the new dataset can be processed.
* Undo in the drawing tools no longer brings back a deleted object at its
  old place after Flip stack, Remove image(s), Insert, Rotate image, Rotate
  axes or Set scaling: drawing undo starts afresh after an operation that
  moves the pixels.
* Restore from backup after Set Dataset Scaling puts the saved profiles, the
  area, the line and Measure back on the restored axes: they no longer lie
  off the image.
* Restore from backup no longer deletes the drawing of a second window that
  draws apart: when the pixels moved since the backup (Flip stack, Rotate
  image…, Remove image(s)), it gets its drawing of the backup's time back,
  as the image does.
* Restore from backup after Remove chunks or Swap z ↔ t shows again the
  chunk and layer that were shown before, not another image.
* Edit > Undo Move no longer stops part-way when one of the moved datasets
  has a backup since: the others go back, the status bar says which stays,
  and its move can be undone once the backup is gone. Undo Move after the
  moved folder or its parent folder was removed no longer ends in
  "Unexpected error".
* Closing the window of a transient stack no longer leaves Edit data, the
  Slice viewer and other tool windows open on the deleted stack: they close
  with it, and values typed in Edit data and not applied are asked about
  first (Cancel keeps the stack).
* The RGB composite window no longer goes on showing the maps as they were
  before File > Revert Changes: it shows (and exports) the maps as they are
  in the reverted experiment.
* The Arrow map dialog of a second window of an image no longer stops
  following the Data Browser once the first window is closed: it now shows
  renamed and removed angle maps, and Magnetism > Arrow map brings it up
  again instead of opening another.
* After a dataset is renamed, its Edit data, Metadata, FFT filtering, Rotate
  image, Particle analysis, Robust PCA background and Spectral PCA windows
  show the new name; before, a window could still say the old name while it
  worked on the renamed dataset.
* A profile dragged onto another graph now takes the new name when its
  dataset is renamed, and goes from the graph when the dataset is removed;
  before, it kept the old name and stayed drawn.
* Robust PCA background of a single image: a Patch stride larger than the
  Patch size left stripes of the image at 0 in both the background and the
  foreground. Every pixel is now covered; the status line says when the
  stride was reduced to the patch size.
* Reference fit: with Energies at All, changing the OD stack's energies (a
  new energy scale, a layer added) while the window was open left the new
  end energies out of the fit. All now stays All.
* Spectral PCA suggested one significant component too many: on a stack of
  exactly three materials it proposed 4. It now proposes the components
  before the elbow of the log-scree plot.
* Reference fit: Add file… on an OD stack in keV took a table in eV (CXRO,
  aXis2000) as keV, so no energy of the stack was in its range and the fit
  was refused. Such a file is now read in eV, and the window says so (a file
  in keV on a stack in eV likewise).
* Spectral PCA, Load I₀ spectrum…: a spectrum exported with File > Export >
  Profile as TXT… could not be loaded ("could not convert string"). It now
  loads, as in the Reference fit's Add file….
* Robust PCA background of a 4D dataset: the saved result's history named
  the chunk shown when Save was pressed, not the chunk analysed.
* Spectral PCA of a 4D dataset: the saved results did not say which chunk
  was analysed; they now do.
* Calculate OD of a 4D dataset with All chunks on: the OD stack remembered
  the I₀ of the chunk shown as the I₀ of every chunk. It now remembers each
  chunk's.
* Fit maps of a normalized XAS spectrum with a Shirley, Shirley (data) or
  Tougaard (data) background gave wrong areas, even negative ones, without a
  word; they are now refused with a message that names the backgrounds that
  work (Linear, Constant, None, Edge steps).
* Fit maps with the default options (heights and background free) gave
  negative areas, and an area % above 100, in pixels where a chemical state
  is missing; they now give 0 there, as the Peak fitting window does.
* Quantify divided one line of a doublet named by its subshell, such as "Fe
  2p" measured over 2p3/2 only, by the cross section of the whole subshell,
  so its amount and at. % came out 2/3 (or 1/3 over the 2p1/2 line alone) of
  the right one; it now uses the cross section of the line that was
  measured.
* Results of the set lost a column when two chemical states of one doublet
  had the same name and default partner names: the second state's main line
  was shown under the first state's partner, whose numbers were missing;
  every line now has its own column.
* Changing the Axis of Peak fitting between kinetic and binding energy left
  every doublet's ΔE as it was, so the partner line sat on the wrong side
  and the fit went wrong; ΔE now changes its sign with the axis (one step of
  Undo).
* Calibrate on a kinetic-energy fit (or the Fermi edge on a kinetic axis)
  started at a small shift, such as −0.003 eV, with Shift enabled, because
  the fitted energy was rounded in the reference box; it now starts at
  exactly no shift until a reference is typed.
* **Apply saved** drift correction moved the partner stack by the last drift
  correction of the selected dataset only: after a coarse and a fine
  correction (or an automatic one and a manual touch-up) the partner stayed
  several pixels off. The saved corrections now hold all of them together,
  manual drift included.
* **Apply saved** drift correction interpolated linearly, on a grid of 1/32
  pixel, whatever Preferences > Interpolation said, so the two stacks of a
  pair were smoothed differently. Layers that are only moved now are
  interpolated as Preferences says, as drift correction moved the dataset
  the corrections came from.
* **Interactive XMC(L)D > Warp** turned the three landmark pairs into a
  wrong warp when w1 and w2 had different axes (one in µm, the other in
  pixels, say): w2 was shrunk instead of shifted. w2 is now shown on w1's
  axes in the warp window, pixel for pixel as the XMCD pairs them.
* **Interactive Calculation** with **Second operation** ticked: in **Align**
  the right pane showed the second result instead of w2 after an arrow key
  or a formula edit, and after Align (or Apply shift) the second result's
  pane was gone. w2 stays in Align, and the second result comes back after.
* **Interactive XMC(L)D** and **Interactive Calculation**: moving w2 with
  the arrow keys (or by a warp) widened every pixel without a value by one
  pixel in x and y, in w2 and in the result, even for a move by whole
  pixels. A gap now moves with w2 and keeps its size.
* **Calculate** and **Interactive Calculation** offered ``where``, but
  refused every comparison, so its condition could not be written. A formula
  may now compare two values, as in ``where(w2 > 0.1, w1/w2, nan)``; a
  comparison counts 1 where it holds and 0 elsewhere.

1.42.11 — 22 December 2026
--------------------------

Fixed
~~~~~

* **XPS lines of the gas elements** were the X-ray Data Booklet's values of
  the gases, against the vacuum level: N 1s 409.9 eV (nitrides and organic
  nitrogen 396.5–400), F 1s 696.7 (fluorides 684–689), and the rare gases
  seen implanted in solids (Ar 2p3/2 248.4 for 241.8 after sputter
  cleaning; Kr, Xe, Ne). Add line, Calibrate and the photoemission database
  use values of solids, each with its source (manual: Photoemission database).
* **Doublet splittings of + Element…** were differences of the booklet's
  rounded energies, fixed in the fit, up to 0.45 eV off: Si 2p 0.40 for
  0.61 eV, Ag 3d 5.7 for 6.0, Cl 2p 2.0 for 1.6, Au 4f 3.6 for 3.67, Cr 2p
  9.7 for 9.25. Measured splittings (Thermo Fisher and NIST, agreeing) are
  used for 61 doublets; Ga and As 3d are doublets now. The 2p levels of
  Sc to Cu and Ce 3d, whose splitting changes with the chemical state, start
  at the metal's (Ce: the oxides') value and are fitted.
* **Auger lines in the photoemission database** were electron-beam AES
  energies (derivative spectra, vacuum level) placed at hν − KE − φ on the
  binding-energy scale: Cu LMM at 562.1 eV for 567.9, C KVV 9.7 eV off.
  They are XPS energies of NIST (Fermi level, peak), at hν − KE; Ag, In, Sn
  and Sb have both MNN lines. Lines the photons cannot excite (Al KLL with
  Al Kα) are not shown. Lines without a measured XPS value are marked
  "(AES)". NIST's Au N67VV, Pb and Bi N6O45O45 lines are added; Ar has both
  L3M23M23 lines.
  Xe 4p is also at the value of a solid (139.7 eV, was 145.5).

1.42.10 — 22 December 2026
--------------------------

Fixed
~~~~~

A seventh search for bugs: what athina records of how a dataset was made,
work that runs in the background while you go on, and the magnetism tools
end to end. Each fix came with a test that failed before it.

* **Drift correction, "Apply the correction anyway?"** (new in 1.42.9)
  applied nothing: while the question was open the finished run forgot its
  dataset. It applies now. **Cancel** also takes away the backup the run
  made and marks the task as cancelled (it stayed "running").
* **A notebook (Jupyter) cell that adds or removes datasets** made autosave
  and File > Save fail while it ran.
* **Fit maps and Moment maps of a stack changed while they ran** (cropped in
  the console, say) failed to save and left the task "running"; on a 4D
  dataset they recorded the chunk shown at the end. They are saved on the
  axes, and recorded with the chunk, they were made of.
* **Quitting while Fit maps, Moment maps or a reference fit run** lost them
  without a word: athina asks.
* **KillWaves in the console** (or a notebook's ``session.remove``) of the
  dataset being drift corrected was accepted; it is refused, as in the menus.
* **Robust PCA background with smoothing** beside empty (NaN) pixels, such as
  a drift-corrected border, mixed the image's median in (2952 for 2380 next
  to the border). The nearest value is used there.
* **Sum rules with energies in keV**: no element was guessed (m_orb and
  m_spin were 3× too small until Fe was picked by hand), the stability line
  was missing, the moment maps p, q, r were labelled eV and the Moment maps
  dialog showed the split in eV.
* **Peak fitting of an absorption spectrum in keV** guessed one edge for an
  L₃,₂ spectrum (one step, no L₂ step): the white-line areas came out 17 and
  21 % low. The edges are those found in eV. In **Fit maps** of a keV stack
  "Positions, within ± 0.3 eV" let the lines move ±0.3 keV; the position map
  was labelled eV and the dialog showed the fit range in eV.
* **Rotate image** (90°, any angle, flip) kept the stack's saved drift
  corrections, measured on the old rows and columns: applied to a partner
  stack rotated the same way, they doubled its drift. They are left out, as
  for Rotate axes.
* **Particle analysis, "Exclude border particles"** kept particles cut by an
  empty (NaN) border, as drift correction leaves (85 of a particle's 113
  pixels). A particle touching an empty region that reaches the edge is left
  out; an empty pixel inside the image is not border.
* **Reference fit, Particle analysis and FFT filter of a 4D dataset**
  recorded the chunk shown when the result was saved, not the one analysed.
* **Loess smoothing with a repeated energy** (a region scan's boundary, or
  two sweeps put together) replaced those points by a fit of the whole
  spectrum: 2.17 for 1.14. They get their mean. With robust passes, a point
  whose weighted neighbours all lay at one repeated energy came out shrunk
  by a factor that depended on the axis's unit (0.035 for about 1.1); it is
  their weighted mean, as in Cleveland's lowess.
* **Tougaard background, "Edge average"** was used at one end only: the
  scaled end met one point, so noise there changed the area twice as much.
* **Normalise to profile and Formula (w2)** with a repeated energy divided
  both points by the second value of w2 (3.75 for 3). The same energies are
  taken point by point; a repeated one otherwise counts as its mean.
* **Moment maps of stacks with an energy measured twice** said "at least
  eight different energies"; it names the energy and its layers.
* **Reference fit records** held a keV stack's energy shift under
  ``shift_eV``, in keV; it is ``shift``, in the stack's unit (older records
  are read as before).

* **O 1s and O 2s** in the XPS line tables, Add line and Calibrate were the
  X-ray Data Booklet's values for O\ :sub:`2` gas, measured against the vacuum
  level (543.1 and 41.6 eV): an oxide's O 1s fitted at 530 eV was calibrated
  by +13.1 eV. They are the solid-state values of Igor athina's table again
  (531.0 and 23.0 eV). (N 1s, F 1s and Cl 2p of the booklet are gas-phase
  values too; they are left as they are for now.)

Igor files (your real experiments read right in every value; these are in
metadata they do not carry):

* **Data units of image waves** (``SetScale d …, "deg"``) were dropped by the
  .ibw, .pxp and .h5xp readers (1D waves kept them): a map of angles was not
  taken for one, and ``WaveUnits(w,-1)`` gave "". They are kept.
* **Layers scaled without units** (``SetScale/P z 700,0.5,""``) were read as
  layer numbers ("index"): Make stack then numbered them, and the energies
  were gone. Only an unscaled axis counts as numbered.
* **File > Open of an Igor .pxp** brought in Igor's root:Packages (the
  procedures' own waves), which Open leaves out of an .h5xp: the same
  experiment opened as two different ones.

The console in Python mode:

* **A part taken with an index lost its axes when stored**: ``layer = s[1]``
  was stored at z = 0 "index" instead of its energy, a series of one layer of
  a 4D wave lost every axis, and ``s[:, 0]`` failed.
* **``np.add(w, 100, out=w, where=mask)``** wrote undefined values where the
  mask was false (a wave as the mask recursed).
* **An in-place operation changed a wave's size** (``img += s`` made one image
  a stack, without its axes); it is refused, as numpy does.
* **``W('::a')``** wrote into the current folder's ``a``, and ``cd('::')``
  stayed put: ``::`` is the parent folder, as in Igor. A path to a dataset
  whose name holds ``:`` (``root:sub:scan.h5:/entry/data``) failed.
* **A name like a command in another case** (``w = w1 * 2``, ``smooth = …``)
  stored nothing.
* **Axes and attributes changed through ``w.xr``** were dropped without a word.
* **``mean`` of a complex wave** failed (and ``WaveMax``/``WaveMin``).
* **``help()`` and ``input()``** froze athina, waiting for the terminal it was
  started from.

What athina records of how a dataset was made:

* **Saved drift corrections** stayed in the old layer order after Flip stack,
  Remove image(s) or Extract (Apply saved then moved each layer by another
  layer's correction), and stayed after Rotate axes swapped x and y. They
  follow the layers now, and go with Rotate axes.
* **Each drift correction records its shifts** (they were kept only for the
  last run).
* **Threshold** with Otsu, Mean or Median recorded the greyed-out Manual value
  as its threshold, and **Edges** other than Canny recorded Canny's
  thresholds; they record only what was used.
* **Energy calibration undone on a saved profile** stayed in its history.
* **Centre histogram** on a part of complex data recorded no shifts;
  **Partition** recorded the region drawn but not the pixels kept after the
  trim to even sizes or a square; **Append/Insert** of a 4D dataset did not
  record which chunk went in.

1.42.9 — 21 December 2026
-------------------------

Changed
~~~~~~~

* **Drift correction asks before it applies a shift larger than a tenth of
  the image** (and than 8 pixels). On images too different to compare (XMLD images at other
  light angles, say) the correlation peak can be a false one: on a real
  stack athina moved layers by 200 to 550 pixels without a word. The
  question names the layers; **Cancel** leaves the stack as it was.

Tests
~~~~~

* **Reference tests**: the 31 cases of the comparison with Igor athina
  (7 December), with athina's results frozen and checked against Igor
  athina's and the right answers; the invariants of 34 image operations;
  and, on the developer's machine, XMCD and an XMLD map of real
  measurements against Igor athina and an independent least-squares fit.

1.42.8 — 21 December 2026
-------------------------

Fixed
~~~~~

A sixth search for bugs: a fresh reading of everything changed since 1.42.1,
files loaded together, the spectra windows driven as a user does, and the
console against Igor's own pages.

Wrong numbers:

* **Fit maps** from a normalised XAS spectrum with a **Constant** or **None**
  background gave areas off by up to 80 % (the pre-edge line the
  normalisation took off had no place in the pixels' model). It goes back as
  a line.
* **Custom calculation** and **Normalise to profile** made up a value where
  w2 has none (a NaN point was interpolated across): ``w1 / w2`` is NaN
  there, as in Igor.
* **ImageStats /G** with a rectangle beyond the image gave the statistics of
  the part inside and ``V_flag`` = 0; as in Igor it computes nothing and sets
  ``V_flag`` = −1. ``binomial`` gave 0 for NaN or INF (NaN in Igor).

Data changed or lost:

* **The console turning an image into a 1D wave** (``Redimension/N=2400 img``)
  removed its ``_undo`` backup since 1.42.7. It stays.
* **Undo of** ``Note`` **in the console** threw away a note typed in the Info
  window since. It is left, and the console says so.
* **Console** ``Reverse``, ``Sort``, ``IndexSort`` and ``Rotate`` **in place**
  moved the pixels and left text, shapes and marks where they were. They are
  left out, as after ``flipRows``.

Files:

* **Load matching** and **Load ID** ignored the active HDF5 import profile
  (each file's largest dataset was taken) and left out the remarks on TIFF
  pages and axes.
* **The "._" files a Mac leaves on USB drives and network shares** made Load
  matching, Load ID and a dropped folder load nothing, with an error about
  another file. They are left out.
* **A text .dat spectrum or a 1D Igor wave** among the images stopped Load as
  stack, a dropped folder and Load matching. In Load as stack each spectrum
  becomes a dataset of its own, as the manual says; a folder or a pattern
  takes only the images.
* **All Datasets of HDF5 Files…** on an athina experiment imported its stored
  arrays (twice, without axes). The experiment is browsed, as Load does.
* **HDF5 import profile**: the Preview names missing axis paths and axis
  values of another length than the data.
* **Text spectra in Windows-1252** got units "�m" and "�C".

Windows and console:

* **A saved profile's window** kept its old y range after the console or a
  script changed the values (since 1.42.4): the curve could be off screen.
  A zoom of the user stays while it shows points.
* ``poissonNoise`` of one number, and a ``{list}`` of complex values for a
  complex wave, ended in a Python error.

1.42.7 — 21 December 2026
-------------------------

Fixed
~~~~~

A fifth search for bugs: numbers checked on the same data stored another
way, every dialog, and what should survive a backup, an undo or Open.

Wrong numbers:

* **Undo of an energy calibration after Restore from backup** shifted the
  energies a second time (700 eV became 698 eV): the backup was from before
  the calibration. Undo and Redo now leave a dataset whose energies no longer
  (or already) hold the calibration as it is, with a message.
* **Domain polar plot** started on Degrees whatever the angle map held: a
  phase map in rad gave one bin at 3.5° in place of two at 30° and 120°. The
  unit is set from the dataset (its units, or its values). A typed bin width
  is shown as the one used (7° of 180° is 6.92°: whole bins fill the period).
* **A map of angles in radians stored as 32-bit numbers** (as files load)
  with one pixel at exactly 2π was read as degrees by the angle histogram and
  the arrow map.
* **Second derivative and curvature of a stack**: C₀ was taken over the
  whole stack, so a dim layer beside a bright one came out as a plain second
  derivative, unlike the preview. Each layer is scaled by itself, as the
  preview shows.

Data changed or lost:

* **KillWaves in the console** left the dataset's ``_undo`` backup behind; it
  could not be restored and blocked every operation on a new dataset of the
  same name. The backup goes with its dataset, and Undo brings both back.
* **The console could write into a backup** (``e_undo = 5``,
  ``Duplicate/O f, f_undo``): Restore then gave the wrong data, or none. It
  is refused, as in the menus.
* **Restore from backup** replaced a note typed after the backup with the
  older one, without a word. The note typed last stays.
* **A dataset note typed and not saved** was lost on Escape or Close without
  a question. The window asks.
* **Windows in a space that was not selected when saving** did not come back
  with Open, Revert or a recovered autosave.

Dialogs and windows:

* **Restore from backup** after a rotation left a second window's own
  drawing on the pixels of the turned image.
* **RGB composite**: Save class mask or class map right after a map changed
  size (in the console, say) raised an error; it shows that the maps differ
  in size, as the window does.
* **Set Dataset Scaling** refused a new Start on an axis of one point (a
  single image's energy) until End was typed too.
* **Remove image(s)**: the prompt says that a count starts at the layer
  shown, and the status line names the layers removed.
* **Set Equal Lateral Dimensions**: the hint says Start removes the first
  rows and columns as stored (the smallest x and y only where the axes
  rise).

1.42.6 — 21 December 2026
-------------------------

Changed
~~~~~~~

* **Restore from backup** keeps the text, shapes, scale bars and marks drawn
  since the backup was made, when every pixel is where it was then: the same
  size and axes, and only operations that change values in between (a
  filter, a background, a normalisation, Centre histogram). They were thrown
  away with the processing that was undone. After anything that moves the
  pixels (a rotation, a crop, binning, drift correction, console commands)
  the backup's own drawing comes back, as before.

1.42.5 — 21 December 2026
-------------------------

Fixed
~~~~~

A third search for bugs: the drawing tools driven by mouse, what leaves the
program (figures, tables, scripts), the RGB composite, experiments saved and
opened again, and the calculations checked on the same data stored another
way (an axis from high to low, other units).

Wrong numbers:

* **XMCD sum rules** of two stacks, and the **moment maps**: a second stack
  stored with y or x from high to low was used mirrored. The area's spectrum
  came from the mirrored place and each map pixel was paired with the mirrored
  one. The two are paired by position now, as everywhere else.
* **Apply saved drift correction** to a stack stored with x or y the other way
  than the one the drift was measured on moved it the wrong way along that
  axis: twice the drift instead of none.
* **Fit XMLD map** with a function that is fitted pixel by pixel (not the
  default one, which is solved exactly): on very small values (a dependence of
  about 1e-6 or less, as for currents in A) or very large ones the fit stopped
  at once in part of the pixels, with K2 up to 11° off and no error counted.
  The result no longer depends on the unit of the values.
* **Baseline, XAS L2,3**: the fit depended on the unit of the intensity, and
  for spectra in counts it was not the least-squares fit (the baseline at the
  L3 edge differed by a few per cent of the edge step). It is the same fit in
  every unit now. The other baseline types are fitted the same way.
* **Segment (domains)** with smoothing: beside empty (NaN) areas, such as the
  corners a rotation leaves, the image's median was smoothed into the pixels
  and they came out "neutral". The nearest value is taken there, as Filter
  does.
* **A measurement mark after ``SetScale`` or ``CopyScales`` in the console**
  stayed at its old coordinates and showed a wrong distance (12 nm for 12 µm).
  Text, shapes, marks, the Measure cursors and a second window's drawing stay
  on their pixels now, as after Data > Set scaling.
* **Arrow map > Save as datasets…** of an XMLD map that was not turned by
  FoVRot: new arrows or a color wheel on the saved block angles forgot the
  turn and lay off by FoVRot. The saved angles keep the fit's history.

Data changed or lost:

* **Compose expression**: a new destination name was completed to an existing
  one that starts with it (``w1`` became ``w10``), and that dataset was
  overwritten.
* **Export graphics**: a typed resolution of 120 was completed to 1200 dpi
  (60 to 600, 30 to 300); ``137,5`` with a decimal comma became 72 dpi.
* **A saved RGB composite whose map was deleted** took another dataset of the
  same name (in another folder) with the old map's levels. It takes its own
  layer, as the manual says, unless the dataset found holds the same values.
* **Python console**: ``w[0][0][0] = 42`` on an integer wave, or on data read
  from a file on demand, changed nothing and said nothing. It is refused with
  the way to write it (``w[0, 0, 0] = 42``).
* **Scripts**: ``session.add`` and ``session.replace`` of xarray data whose
  axes are not called z, y, x dropped every axis. They are taken by position,
  with their coordinates and units.

Drawings and windows:

* **Rotate by FoVRot** and console commands that move the
  pixels (``DeletePoints``, ``InsertPoints``, ``Redimension``,
  ``MatrixTranspose``, ``ImageTransform flipRows``/``flipCols``) left text,
  shapes and marks at their old places while the features moved; Rotate image
  > Overwrite did so in a second window of the image. They are left out now
  (scale bars and color wheels stay); a backup keeps them.
* **A second window's measurement marks** did not go with their layer after
  Remove image(s), Flip stack, Insert or Append.
* **Arrows that take a 4D map of angles** shown in another window stayed at
  the old chunk when the chunk changed.
* **After Open experiment** the last window restored was the active one, not
  the one that was active when saving, and the experiment counted as changed
  at once.
* **RGB composite**: choosing a map of huge values with a narrow spread raised
  an error from the threshold.
* **Command line**: ``apply`` with a layer that does not exist or a number
  where a list is needed, and ``pyathina.batch_align`` on a 4D file, ended in
  a Python traceback; they end in one line.

1.42.4 — 21 December 2026
-------------------------

Fixed
~~~~~

A second search for bugs, in the windows the last one did not reach and in
the fixes of 1.42.2 themselves.

* Three faults that came with 1.42.2:

  * **Console Undo** refused a line that changes one wave twice
    (``w = 2; w += 1``) with "was changed since", and left it half done.
  * **A map of directions kept in another range** than −180…180 or 0…360 (such
    a map with 30° added, say) was averaged as plain numbers by Binning,
    Average stack and the averaging filters: across the wrap the mean came out
    opposite. Any map that spans no more than one turn is a map of directions
    again.
  * **Slice viewer, Draw path**: in a view whose axes have very different
    units (metres across, eV up) the second click of a path was thrown away.

* **Angle histogram** > Series > one rose per dataset counted a dataset stored
  the other way round (y from high to low) in other pixels than the ROI or
  the **Only where** map names.
* **Arrow map** of a stack without units guessed degrees or radians from the
  first layer and took the arrows from the layer shown: 120° was read as
  120 rad. It reads the layer the arrows take, as the angle histogram does.
* **A curve added to another graph** kept the values it had when it was added.
  After its dataset changed, **Custom calculation…** and **Normalise to
  profile…** (``w1 / w2``) divided by the old values under the dataset's name.
  Added curves follow their dataset now.
* **A saved profile's window** was closed and opened anew at every change of
  the profile (console, Edit data): a second window of it, curves added to
  it, the zoom and the window's place were lost. The windows stay and show
  the new values.
* **Edit data** kept showing the old numbers after the dataset changed
  elsewhere. With nothing typed in it, the table follows.
* **Rotate image** > Overwrite left text, shapes and marks at their old places
  while their features moved. They are left out of the rotated image, as for a
  new image (Restore from backup brings them back); color wheels and scale
  bars stay.
* **Angle histogram**, **Only where**: the threshold had four decimals, so a
  map of small numbers (1e-6) could not be thresholded.
* **Fit maps**: pixels fitted one by one because of empty points now move the
  progress bar.
* **Insert points** and **Redimension** to billions of points in one row froze
  the program while it filled the memory with the wave's scaling; they are
  refused in words, as Make is.

1.42.3 — 20 December 2026
-------------------------

Changed
~~~~~~~

* **Fit XMLD map**: **FoVRot turns the** starts with **Color wheel and
  arrows**: the image is flipped but not turned (:ref:`xmld-unturned`). A
  choice of **Image** is remembered for the next fit, as before.

1.42.2 — 19 December 2026
-------------------------

Fixed
~~~~~

What a search for bugs through the whole program found.

* **Fit maps** of a stack whose Z profile has a **Z scale** of its own were
  fitted on the dataset's layer values, not on the energies the fit was made
  on: the peaks came out in the wrong place, or the areas wrong.
* **Fit maps**: one empty value (NaN) in a pixel's spectrum emptied that pixel
  in every map, and one empty layer emptied the whole maps, while the message
  said every pixel was fitted. Such pixels are now fitted on the points they
  have.
* **Second Derivative and Curvature**: a smoothing box of an even width moved
  the bands by half a pixel for each pass. The preview of a wide map was drawn
  with its axes exchanged. Data of fewer than three points along the axis are
  refused in words.
* **Convert Angles to k**:

  * with two angles, the k axes were taken from the highest energy alone and
    cut off part of what was measured at lower energies;
  * an energy axis in meV (or keV) was read as eV;
  * on an angle axis in radians, the normal-emission angle (typed in degrees)
    was subtracted as radians;
  * when the layers were converted, the result kept the layer names and
    per-layer settings of the angles;
  * complex data are refused before the dialog opens.

* **An unwrapped phase** (values beyond one turn) was folded back into one
  turn by Binning, Average stack and the filters that average angles as
  directions. Such maps are now averaged as plain numbers.
* **Slice viewer**:

  * a point added to a named path, or removed from it, moved the names to
    other points (also in the saved profile);
  * the names of a removed path labelled the next line and its axes;
  * points clicked with **Draw path**, then left by pressing the button again,
    came back as the start of the next path;
  * a click on the path to add a point also moved the cuts, and a right-click
    on one of its points opened two menus;
  * two clicks at one place made a path without length (Save then failed) or
    a point too many;
  * profiles saved from 4D data did not record their chunk;
  * with **Average** above 1, the line below the views read one slice under
    the mouse, not the averaged value the picture shows;
  * **Export graphics** could write over a file the data were loaded from;
  * it failed to open on an image whose colors were switched to HSV.

* **Console**:

  * **Undo** put a wave back as it was before the command, also when a menu or
    a window had changed it since: that later work was lost. Such a wave is now
    left alone, and Undo says so.
  * **Note** and Python's ``NewDataFolder`` were not steps for Undo, so Undo
    took back the command before them instead.
  * In Python mode a ``for``, ``if``, ``def`` or ``with`` block could never be
    run: the empty line that ends it did nothing.
  * ``Concatenate/KILL`` with the same wave twice ended in an error.
  * A wave of billions of points in a single row is refused before it fills
    the memory with its scaling.

* **Command palette**: Enter on a command picked in the list pinned it to
  Favorites instead of running it.
* **Compose expression**: a wave with an apostrophe in its name, inserted from
  the menu before ``+``, gave "cannot combine a string and a number".
* **Kill waves** said ⌘Z in the console brings the waves back; it is typing
  ``Undo`` there.
* **Browse experiment**: with a filter typed, copying a folder (or Select All)
  also took the datasets the filter hid. Return on the selection now works on
  the Mac, also on a folder.
* **Text spectra**: an empty spreadsheet row (``;;``) cut the spectrum in two
  and lost the shorter part, with the column names when it came first. Files
  in UTF-16 (Excel's "Unicode text") were refused.
* **Export CSV** in Angle histogram, Particle analysis and the polar domain
  plot cut a name such as ``Co_778.9eV`` at its last dot and could replace
  another file without asking.
* A 4D dataset with one layer in each chunk, exported as TIFF, loaded back as
  3D.
* **Expression…** on a profile kept only the real part of a complex result
  (the root of a negative number) without a word; division by zero in whole
  numbers ended in an error.
* **Copy values** of a complex profile shown as real and imaginary left out
  the imaginary curve.
* **Second Derivative** offered "with a backup" for the preview of Interactive
  XMCD, which has none.
* **Export graphics** of a very long, thin image at a large width ended in
  "argument 2 overflowed"; the size is now refused in words.
* **Angle histogram** > Series on a stack of hundreds of layers froze the
  program for minutes; a series shows up to 100 roses.
* **Particle analysis** could not paint a layer without values.
* The status bar kept saying "Opening…" after a file failed to open. **Edit
  data** and **RGB composite** ended in an error on a dataset without points.

1.42.1 — 19 December 2026
-------------------------

Fixed
~~~~~

* **Convert Angles to k**, checked against the ARPES packages erlabpy and
  PyARPES after a map came out ten times too small:

  * Two angles with the sample tilted: the cosine was on the wrong axis. It is
    ``k₁ = K √E sin α``, ``k₂ = K √E cos α sin β`` now (a few percent at 15°).
  * New: **the deflector** as the second angle, for Scienta DA30 maps
    (Ishida and Shin, 2018).
  * The dialog says what it reads before converting: the angles, the kinetic
    energies and the k range they give. An axis that does not look like angles
    in degrees shows in red, with the reason: numbers that are not degrees were
    the cause of the small map (:doc:`how_to_band_maps`).

1.42.0 — 19 December 2026
-------------------------

New
~~~

* **Image > Second Derivative and Curvature…** makes the broad bands of a band
  map visible: the second derivative or the 1D curvature along an axis (the
  layers of a stack count as one), the 2D curvature or the Laplacian over two,
  after a box smoothing, with a preview. The result is a new dataset
  (:doc:`how_to_band_maps`).
* **Data > Convert Angles to k…** puts photoemission data measured against one
  or two emission angles on axes of momentum in 1/Å, and a photon-energy scan
  on kz with an inner potential (:doc:`how_to_band_maps`).
* **Draw path** in the Slice viewer (it was Draw line): click several points
  for a path such as M–Γ–K–M; the profile and the plane run along all of it,
  with a mark at each point, and the points can be named. A drag still draws a
  single line (:doc:`basics/slice_viewer`).

1.41.0 — 19 December 2026
-------------------------

New
~~~

* **Window > Close Window** (**⌘W**) closes the window in front and keeps its
  data. The Data Browser stays: it is athina itself.
* **Copy values** in the Z, line and saved profile windows (**⇧⌘C**, or the
  graph's right-click menu) copies the curves' numbers as text, to paste into
  Igor or a spreadsheet. **Copy** and **⌘C** still copy the picture.
* **Browse experiment** without dragging: select rows and press **Return**,
  double-click a dataset or press **Copy to Current Folder**. A line at the
  bottom filters by name, and every column shows whole.
* **Slice viewer**: **Esc** leaves drawing and **⌫** removes the drawn line or
  area; **Copy** and **⇧⌘E** take the Profiles column with the views; a
  right-click in a view gives its commands; **Slice viewer** is in the image
  window's right-click menu; a new viewer opens as the last one was left.

Changed
~~~~~~~

* In the Slice viewer the drawing tools are **Draw line** and **Draw area**
  (the column's pages are Line and Area), and the column's titles are shorter,
  with their whole text as the graph's tooltip.
* Opening an experiment, or reading one to browse, shows the wait cursor.
* One spelling, "color", in menus, dialogs and the manual (**Image > Color**,
  **Color wheel**). Sum rules' **Copy** is **Copy table**.

1.40.1 — 19 December 2026
-------------------------

Fixed
~~~~~

* **Slice viewer**, found by a review of the new profiles:

  * The plane under a drawn line was painted on an even grid: on an uneven
    axis (energies in finer steps at an edge) its rows stood beside their
    values. The saved plane was right.
  * A drawn line or area stayed at its old numbers after **Change Scaling**
    of the dataset; it is removed now.
  * Of a map of angles, the profile along a line with both **Line width** and
    **Average** above one was a mean of mean angles (up to a degree off in
    noisy maps); it is one circular mean now.
  * **⌘C** copied a single view and left a status line in the window that
    took room from the views; it copies the three views, as **Copy**.
  * After a switch between the light and the dark appearance the curves kept
    their old color (black on dark).
  * **Save** says in the viewer what it saved; ``KillWaves`` in the console
    closes the viewer of the dataset it removed.

* **Browse experiment**: sorting stopped with an error at names such as
  ``fit_10²``.

1.40.0 — 19 December 2026
-------------------------

New
~~~

* **Profiles in the Slice viewer**. Click a view's dot for the profiles along
  its two lines, docked to the view. **Profiles** shows a column with the curves
  along the three axes where the cuts cross; **Line** and **Area** draw in any
  view for the profile along a line, the plane under it, or the mean over an
  area. **Line width** averages across the lines, and shows on them as a band.
  Every curve follows the cuts, and **Save** keeps one as a dataset with
  its record (:doc:`basics/slice_viewer`).

Fixed
~~~~~

* Large waves of Igor Pro 9 ``.pxp`` experiments were missing from the
  browser: Igor 9 keeps waves from about 100 MB in records of their own, which
  athina skipped without a word. They open now, with their scaling, units,
  note, labels and long names (:doc:`file_formats`).
* The columns of **Browse experiment** sort when you click their titles: by
  name (wave2 before wave10), shape, size or type, with the folders on top.

1.39.0 — 16 December 2026
-------------------------

New
~~~

* **⌘I** in the **Slice viewer** puts a cursor on each of the three views to read
  the values. Drag it, or move it with ⌥ and the arrow keys; the cuts stay where
  they are (:doc:`basics/slice_viewer`).

1.38.0 — 16 December 2026
-------------------------

Changed
~~~~~~~

* The **Slice viewer** opens from the stack selected in the Data Browser, with a
  right-click or **View > Slice Viewer**; its image need not be displayed. With
  an image window in front it opens that image, as before
  (:doc:`basics/slice_viewer`).

1.37.0 — 16 December 2026
-------------------------

New
~~~

* **View > Slice Viewer** shows a stack in three linked views: cut along its
  rows, its columns and its layers, as for band maps (kx, ky, energy). Drag the
  colored lines, click, or type an index or a value to move a cut. Neighbouring
  slices can be averaged, and a cut is saved as a dataset of its own
  (:doc:`basics/slice_viewer`).

1.36.0 — 14 December 2026
-------------------------

New
~~~

* **Fit XMLD map without turning the image:** **FoVRot turns the** > **Color
  wheel and arrows** flips the stack but does not turn it, so the pixels stay as
  the camera took them: no interpolation and no empty corners. The map holds the
  same angles. Its color wheel and its arrows start at −FoVRot, and athina says
  when they are set to show other directions. **Image** turns the image as
  before; athina remembers your last choice (:ref:`xmld-unturned`).

Changed
~~~~~~~

* When you rotate or flip an XMLD angle map, a color wheel that shows its
  directions turns along, as the arrows do. It stayed behind, and was wrong by
  the turn.

Fixed
~~~~~

* **Fit XMLD map** on the Mac: the line of **Angles** showed the first five
  only. It is as wide as the dialog now.
* **Remove background** with a drawn line (1.34.1 and 1.35.0): when a
  calculation ended at the very moment the line was finished, athina could
  crash, or look for the line in another window of the image.

1.35.0 — 14 December 2026
-------------------------

New
~~~

* **Window > Window Title…** (**⌘Y**, as in Igor; Ctrl+Shift+Y on Windows and
  Linux) gives an image window or a graph a title of your own. The dataset
  keeps its name, and an empty title brings the usual one back. Titles are
  saved with the experiment and in saved graphs (:ref:`window-title`).

Fixed
~~~~~

* **⌘I** in the Data Browser (show metadata) did nothing on the Mac once a
  command had been used on an image or a graph: **View > Info Cursor** has the
  same key and took it.
* With **1:1** on, an image window was painted again and again at some sizes:
  the image flickered and athina kept the processor busy.
* A line drawn on an image in a view zoomed far out took all the memory, and
  athina stood still: it was sampled once per pixel, wherever it went. A line
  has 100,000 samples at most now.
* Emptying an image from the console while its window was open
  (``Make/O/N=(0, 5) w``) ended in an "Unexpected error". Its window closes now,
  and an image without pixels says so when you display it.
* A window with a long name without spaces widened the **Spaces** panel.

1.34.1 — 14 December 2026
-------------------------

This release repairs what a search through all of athina found, by using it at
random and by reading its code part by part. Under each heading, what changes
numbers comes first: look there for results you still work with.

Changed
~~~~~~~

* **Two energy scans taken in opposite directions** (700 to 720 eV, and 720 to
  700 eV) are paired by energy in **XMC(L)D**, **Calculate**, **Normalise by
  stack** and **by line**, **Calculate OD** with I₀ from a stack, and **Combine
  into 4D**. They were paired layer by layer, so each result mixed two energies.
* After **Normalise by image** and **Normalise by line** the reference stays
  selected in the Data Browser. The result was selected before, so the next
  image was divided by that result.
* 4D data with **All chunks** on: **Normalise by image** and **by stack** divide
  each chunk by the same chunk of a 4D reference (they used the one it showed
  for all), and **XMC(L)D**, **Calculate**, **Apply saved** drift corrections and
  manual drift work on every chunk. The history names the chunks.
* What you type into a **number box** counts for the button pressed next. **Run
  fit**, **Save**, **Subtract** and the like went on with the number from before,
  as most buttons do not take the focus. A comma is the decimal point in every
  box: 3,67 became 367, and on a computer set to Swedish or German so did 3.67.
* **Append** and **Insert** ask first when the stack would lose its energies,
  because the image added has none (an XMC(L)D image, say). Distance and angle
  marks stay on their image.
* **Exports ask before they replace a file**, and never write onto a file that
  data of the experiment were loaded from: **Image/stack…** suggested the raw
  ``.tiff`` file itself. ``Co_778.1eV`` and ``Co_778.9eV`` are two names now; the
  last dot was taken for an ending, so both became ``Co_778.png``.
* **Load** on an athina experiment opens it in **Browse Experiment**. It gave
  every dataset twice, without axes and units.
* In the console, ``MatrixOp`` overwrites an existing dataset only with ``/O``, as
  in Igor, and an assignment in which a wave reads itself follows Igor's order
  (see *Console and scripting* below).

Fixed
~~~~~

Images and stacks
^^^^^^^^^^^^^^^^^

* On images with a scale (in µm, say), an area whose borders lie exactly on
  pixel borders could take in one more row and column than it should, by
  rounding: in **ROI stats**, **Partition region**, Z-profiles and the
  statistics of Interactive XMC(L)D, among others. Circles and ellipses could
  miss pixels that lie exactly on their outline.
* **Normalise by image**, **Normalise by stack**, **Calculate OD** with I₀ from a
  dataset, **Polar plot**, the **RGB composite**, **Only where** in the angle
  histogram and the **arrow map** used a second dataset mirrored when its x or y
  axis runs the other way than the first one's.
* A formula with a value too many, such as ``sqrt(w1, w2)``, wrote its result into
  the dataset w2, in **Calculate** and **interactive image calculation**.
  ``maximum`` and ``minimum`` take any number of values.
* Averages of **maps of angles**, such as an XMLD angle map, are circular means
  in **Average stack**, **Average chunks** and the **Average** and **Gaussian**
  filters, as in **Binning**: +89° and −89° gave 0° instead of 90°.
* **Otsu's** threshold (**Threshold**, **Segment domains**, **Particle analysis**)
  put one grey level on the wrong side of its split, and **Yen's** too. On images
  of a few counts a pixel that could be a third of the pixels; on ordinary ones
  it is less than one in a hundred.
* **Filter**, **Flatten** and **Edges** mixed the median of the whole image into
  the pixels beside those without a value, such as the empty corners of a turned
  image. They use the nearest pixels now.
* **Set dataset scaling** replaced uneven energies by evenly spaced ones when only
  another axis or a unit was typed: an axis whose start, step and end are left
  keeps its points. The area, the line and a zoomed view stay on their pixels;
  they moved to others, and with them the profiles.
* **Particle analysis**: on pixels that are not square the eccentricity was wrong;
  the perimeter and the circularity, which are counted along the pixels, are left
  empty there. A typed **Manual** threshold was replaced at each change of layer,
  the table sorted its numbers as text, and a layer that cannot be analysed kept,
  and saved, the particles of the layer before.
* **Particle analysis** with a large radius for the rolling ball, **Opening** or
  **Closing** took tens of GB of memory (10 GB at 100 pixels for the last two), which
  could end athina. They need none of it now. An opening or closing larger than a side of
  the image marked pixels that were not there.
* **Interactive image calculation** says when a formula cannot be calculated;
  **Save** kept the image of the formula before, with the new one in its history.
* **Interactive XMC(L)D**: **Stats** count the pixels of any area (circles, ellipses
  and polygons were left out), and those of w1 and w2 are right after a command
  turned the preview. Contrast levels typed for the result no longer change the sum.
  The arrow keys moved w2 while a number was typed: type it, press **Return**, and
  they move w2 again. They move it the way you see on an axis that runs backwards.
* **Normalise by line** with a complex reference uses the part its window shows,
  and the history says which.
* Images of one value up to rounding no longer stop the RGB composite, Particle
  analysis, thresholds, Segment domains and the histogram with "Too many bins for
  data range".
* **Flatten…** and **Filter…** with a **Median** over some 200 pixels and more could end
  athina, with the unsaved work: the memory it takes grows with the fourth power of the
  size (12 GB at 201). A size that does not fit is refused, and the largest that does is
  named; ``MatrixFilter`` in the console does the same.
* **Resample**, **Rotate image…** and **Rotate by FoVRot** refuse a result larger than
  half the computer's memory before they start: a digit too many, or an image whose x
  and y pixels have very different sizes, could freeze the computer.
* **Unpack to source** of a stack dragged in from an earlier save of the
  experiment, together with its images, overwrote the experiment's own images. It
  writes into the imported ones, and its question names the datasets.
* **Rotate image…** says that an image has an uneven axis; it ended in an "Unexpected
  error".
* **Undo rotation** (**Rotate (meta)** pressed again) also undid what was done
  before the rotation. It is offered only when the rotation is the one change
  since the backup; otherwise use **Restore from backup**.
* **Restore from backup** brings the whole dataset back when it became 4D since
  the backup; it replaced one chunk. **Restore this backup** closes every window
  of the backup.
* **Background** with **Profile sampled from drawn line**, given up by closing the
  image, ran all the same when the image was opened again and a line was drawn.
* The history of **Robust PCA background** has the settings of the run that made the
  result, not those shown when it was saved. Quitting athina while it ran closed all
  windows but left athina running; it asks to wait or cancel first now.
* A command that changes the size of 4D data shown in two windows ended in an
  "Unexpected error" when a t-profile was open.

Drift correction
^^^^^^^^^^^^^^^^

* **Auto drift** on images with a round field of view put its regions on the edge
  of the field, which stands still, and so missed most of the sample's drift. It
  takes regions inside the field now.
* With **Cumulative** ticked, every layer after one that could not be measured (a
  blank one, say) was off by the drift across it.
* **Registration** and **Feature** with only **Allow scale** ticked also turned the
  layers, and Registration skewed them, with **Allow rotation** ticked too. What is
  unticked stays out.
* **Registration**, **Feature** and **Apply saved** work on images of 32-bit whole
  numbers (Igor waves, say), and **Correlation** on very small values, such as
  currents in A. They no longer make the gaps of a layer larger than its move does.
* The message and the history say what was done: of a layer that **Registration**
  or **Feature** could not fit, that phase correlation shifted it (they said "left
  unshifted"); the layers that failed also with **Whole pixels**; with **All
  chunks** the chunk and the layer. The history of Registration named cubic
  interpolation where it is linear.

Profiles and image windows
^^^^^^^^^^^^^^^^^^^^^^^^^^

* A scale set in the **line profile** (**Scale**, **Calibrate**), the **Z-profile**
  (**Set scale**) or the **plane profile** was kept for the next image, whose
  distances or energies were then shown and saved wrongly. It holds for the image
  it was set on.
* In the **plane profile** of a stack with uneven energies (finer steps at an edge,
  say) the rows were drawn evenly over the axis, away from their energies, and a
  line profile drawn on it had its values at wrong distances.
* **Line profiles** and **plane profiles** of a map of angles or of a phase went
  through 0° between +179° and −179°. Each point takes the nearest pixel's angle
  now, and a wider strip the circular mean.
* The **XPS profile** took the **STV** and the photon energy of the first image for
  every layer, so its energies were off by the difference.
* An open **Z-profile** or **plane profile** went on showing, and saving, the old
  values after its dataset was flipped, filtered, aligned or restored; so did a
  line profile drawn on a plane profile. In the **RGB composite** a map that
  changed kept the **Otsu** threshold of its old values.
* With a plane profile open, the line profile stopped following the layer once the
  line had been moved, and **Save** kept the old layer's values. **L** and
  **Measure distance** went to the plane profile although the image was in front.
* The dashed line in the **Z-profile** and the **plane profile** moved when another
  image was stepped through its layers, or another 4D dataset through its chunks. Open
  **line, plane and XPS profiles** go on following their image while its line is hidden,
  as it is after drawing a circle with **Draw**.
* A **line profile** along a line of a whole number of pixels had one sample too
  many in windows of some sizes, and its samples lay between the pixels.
* Line and plane profiles had gaps along a row of pixels beside one without values
  (the border a drift correction leaves, say). Only the samples that use such a
  pixel are left out now.
* A line profile scaled with **Scale** or **Calibrate** was read wrongly by
  **cursor A** (pixels times the new unit); its saved copy had the old unit, and
  was drawn too short when dropped on the graph it came from.
* With a line on the image, **Z-profile** in the marquee's menu, an open Z-profile,
  the t-profile and the **angle histogram** did not see the area beside it.
* The **angle histogram** of a complex image's phase could read radians as degrees,
  and **One rose per layer** of it stopped with an error.
* Distances no longer have a unit they do not have: along µm and eV at once, on a
  plane profile, and after **Set scale…** in **Measure**.
* Very small numbers were taken for zero: distances on axes in metres (the
  reciprocal distance of a plane profile, the **Scale** dialogs, polygons of the
  drawing tools, **Measure > Set scale**), and the levels of an RGB composite of
  currents in A.
* **Show saved profiles** has a tab for each x axis: profiles in pixels and in µm,
  or in kinetic and binding energy, shared one axis with one label. It opens for
  complex images, too.
* Images with a pixel of Inf, as a division by zero gives: their **histogram** was empty;
  **Hist** in **Show saved profiles** froze athina; and there, in **FFT filter**,
  **Particle analysis** and the PCA tools they were black. Contrast and histogram follow
  the finite values now.
* Profiles of 4D data record their chunk, and what the 1D tools make of a
  **t-profile** is a t-profile again, with its time axis.
* **Presets** kept the line or area for the wrong image when another one was in
  front, brought a circle back as a rectangle, and restored on the image of the
  saving instead of the active one. **Compare** could take another layer than the
  profile's.
* Open profiles kept the old name of a dataset that was renamed or moved, and so did
  what they saved. Saving a Z-profile of an Interactive XMC(L)D result no longer says
  that its source is missing.
* An experiment saved with a **line profile** open comes back with the profile's scale
  and with its line on the image.
* With two windows of the same image, the marquee and right-click commands of the
  second one, **Click + advance**, the image export, **FFT filter**, **Particle
  analysis**, the PCA tools and **Edit data** used the layer, the area or the view
  of the first. **Background** looked for a line drawn in the second one there, too.
* Contrast levels set within a tenth of a second after **Tight** resized an image
  window were replaced by the ones from before.
* Some narrow images opened with their pixels 4% out of square: the toolbar took a
  second row when its **Active** badge showed.
* The **RGB composite** follows maps that are removed or renamed, a new experiment,
  and changes made in the console.
* The **EPP** field of the XPS profile shows its whole number.

Spectra and fitting
^^^^^^^^^^^^^^^^^^^

* **Peak fitting**, **Background** and **Calibrate energy…** did not see the axis
  name of spectra loaded from text files or Igor waves: kinetic and photon energies
  were fitted as binding energies, and a Shirley or Tougaard background was
  computed from the wrong side.
* **Save fit** in Peak fitting, and **Subtract** and **Save** in **Baseline** and
  **Background**, took the name and the area that the profile showed at that moment:
  a fit of one sample could be saved as another's after its Z-profile had moved on.
* **Quantify** could give wrong atomic %: a fit changed after **Save fit** counted
  twice while its window was open; σ, ÷ I₀ and unticked lines were forgotten when
  the window was closed; 12,000 changed to 12,500 was taken as 12.5; and a doublet
  measured over one of its lines was divided by the cross section of both.
* **Fit maps** of a spectrum calibrated before Peak fitting was opened fitted the
  stack beside the lines. From a normalized spectrum pixels failed to converge with
  free positions or widths.
* **Sum rules** took two spectra whose energies differ by a few meV as measured at
  the same ones, which put an error on m_orb. **Results of the set…** showed the
  moments of the old spectra after another **w1** or **w2** was chosen.
* Fits of **very small or very large intensities** work: a spectrum in A came back as
  it was started, and sums above 10⁷ counts had wrong errors.
* The **±** in Peak fitting is **± —** for a value that the data do not determine (it
  was near 0), the partner of a doublet has its own, and the errors of overlapping
  lines above 100 000 counts are right: they could be ten times too small. A position
  is shown, copied and exported with the digits of its ±: 1402.12346 ± 0.00031.
* Stepping through a **set** could show one spectrum's fit on another's axis,
  normalization or energies; each keeps its own.
* **Normalize: edge step = 1** and **+ Step** put the edge of a scan measured in
  regions at an energy where two regions meet.
* A **template** brings its edge-step points, step shape, width and ratio along.
* **Baseline**: polynomials of order 5 and above went wrong at energies of several
  hundred eV; the nodes taken from **Auto** stood at wrong heights on a falling
  axis; and ``hillequation``, ``exp`` and ``power`` fit the curves they are named
  after. **Remove last** takes the node added last, and the **arc depth** takes values
  small enough for a spectrum in A.
* **Background** has nothing to save while its region holds fewer than two points; it
  saved the result of the region before.
* Curves divided by their mean, maximum or edge step no longer keep the unit of the
  spectrum. Curves and maps of a fit at an L₂,₃ edge are named after their lines
  (``Fe_fit_L3``); both were ``L``.
* **Expression…**: ``maximum`` and ``minimum`` of three or more lines left out all but
  two, every expression failed with nine or more curves on the graph, and the dialog
  started with ``False`` instead of ``w1``. **Remove** in the 1D data processing panel
  could take off another curve than the one named.
* On a **log x axis**, **Trace calcs**, **Region mean** and **Region max** and the layer
  line of the Z-profile were in the wrong place.
* **Hampel outlier filter** takes a spike off a constant background.
* **Calibrate** offers a line only after the fit was run, dragging the **fit range** is
  one step of **Undo**, and the **Photoemission database** says when curves are left
  out of its plot.

Files and experiments
^^^^^^^^^^^^^^^^^^^^^

* Igor **.h5xp** files: the axes had each other's units (an energy axis in µm) and no
  labels, and 1D waves were left out without a word. They are profiles now, as from
  ``.pxp`` files. Units such as µm and °C of ``.ibw`` and ``.pxp`` waves are read whole.
* With an **HDF5 import profile**, a stack whose energies did not fit its images one to
  one (a scan that was stopped, say) had layers at 0, 1, 2… eV. It takes the energies,
  or numbers the layers and says so. The dialog has the **T axis** of 4D data, asks
  before a guess replaces a saved profile, and no longer guesses the values of x for y.
* **TIFF**: a stack whose pages were written one by one came in with its first page
  only, an ImageJ stack of three or four channels as one gray mixture, and a gray
  picture with transparency as layers of two columns. Files compressed with LZW open.
* **HDF5** files whose axes are attached to their data (as in netCDF), or whose images
  are in other files they link to, load. **Browse…** opens files whose groups differ in
  case only. A scan stopped before its first image is named in the status bar.
* Complex ``.npy`` and ``.tif`` files load as complex datasets.
* **Dragging from a browsed experiment**: a 4D dataset arrived with one chunk only, a
  saved profile lost its image, and a dataset whose name was taken lost its backup.
* **Saving onto a disk without enough free space** could end athina, with the unsaved
  work. It says how much is needed and free before it starts.
* **Save Experiment As…** keeps a name with a dot: "Sample 2.1" was saved as
  ``Sample 2.h5``, over a file of that name. An experiment stays readable for the people
  it was shared with, and an invisible NUL character in a note no longer stops saving.
* The **original** of large 4D data took the scale and the metadata of its dataset when
  the experiment was saved.
* An experiment recovered from its autosave copy is not offered to a second athina
  started meanwhile. On Windows, temporary files of 4D data that a crash left behind
  (over 1 GB each) are deleted at the next start.
* A PDF or SVG figure that could not be written is reported.

Data Browser and windows
^^^^^^^^^^^^^^^^^^^^^^^^

* A dataset with a superscript after a number in its name, such as "flux 10²", left the
  Data Browser empty.
* After a drag to a folder that holds a dataset of the same name, the next click on its
  image ended in an "Unexpected error". The new name shows everywhere; **Undo Move**
  brings the old one back; and files dropped on a folder get no number because another
  folder has their name.
* **Clean Up Experiment…** deletes the backup of a dataset with it, and says so.
* Removing a folder, or **Average and delete**, closes the tools open on its datasets.
  Where a window stays open, saving says that its dataset is gone.
* With an **Interactive XMC(L)D** window in front, **Make copy** opened another dataset
  and **Partition** did nothing; athina asks to save the result first. A filter or a
  rotation made on the preview comes after the XMC(L)D in the history.
* **Spaces**: with an image open in two spaces, closing its window in one moved the
  other out of its space.
* The buttons of the Data Browser move to a second row in a narrow window, and on the
  Mac **Show saved profiles**, **Auto** and the buttons of the empty Data Browser are no
  longer cut off.
* **Set dataset scaling** shows the beginning of a number longer than its field: a
  step of 2.857142857 read 85714285714. On the Mac the path fields of an **HDF5 import
  profile** are as wide as the window.
* The note in the **Import** window says what **Load** does with a folder.

Console and scripting
^^^^^^^^^^^^^^^^^^^^^

* Calculations with **datasets of whole numbers** (8-, 16- or 32-bit) gave wrong numbers
  without a message when a sum, difference or product did not fit into that type:
  ``(a - b)/(a + b)`` of two 16-bit images, for instance. They are worked out in double
  precision, as in Igor.
* Assignments in which a wave reads its own earlier columns, layers or chunks
  (``stack[][][1,] += stack[p][q][r-1]``) follow Igor's order; they used the old values.
  So ``stack = stack[p][q][r]/stack[p][q][0]`` no longer normalises a stack to its first
  layer, as it does not in Igor: divide by a copy. The console prints a note when a
  command reads a point that it has set.
* ``DeletePoints``, ``InsertPoints``, ``Redimension`` and ``CopyScales``, and the dialogs
  of **Make/Edit data**, replaced uneven energies by even ones; ``Concatenate`` made up
  the energies of the images it joined (700, 701, 702 eV); and ``MatrixOp`` lost them with
  functions such as ``replaceNaNs`` or ``clip``.
* ``MatrixFilter`` mixed the layers of 4D datasets, ``NaNZapMedian`` left holes of NaNs
  open, ``ImageTransform/G=2`` and ``/G=3 transposeVol`` were exchanged, and ``ImageStats``
  takes 4D datasets.
* ``Make`` with an error in its expression replaced an existing dataset by zeros, and
  **Test** in **Compose expression** stored a list of values. Neither changes anything now.
  The console has Igor's ``gauss`` function.
* ``KillDataFolder`` without a name removed everything in the current data folder.
* Commands on **complex waves** ended in a Python error. ``Differentiate``, ``Integrate``,
  ``Smooth``, ``sum``, ``mean``, ``area``, ``faverage`` and ``norm`` work on both parts, as in
  Igor; others say in one line that they need real values.
* ``Execute`` could use the old values of a wave changed by an earlier command of the same
  text; ``WaveList`` takes Igor's options on type and size; ``Integrate`` uses the last edge
  of the bins and ``/DIM=-1``; ``poissonNoise`` passes NaN on; ``w[*]`` is the last point;
  ``Duplicate/O`` and ``Make/O`` do not keep the old note; and ``cmplx(1, Inf)`` keeps its
  real part.
* ``Crop``, and ``crop`` of ``pyathina cli apply``, with a region that starts left of or above
  the image took pixels from its other side.
* **Make/Edit data** works with datasets called x, y, z, t, p, q, r or s, or with an
  apostrophe in their name, and **Insert points…** takes NaN and Inf. ``W("Fe/Co ratio")``
  finds names with ``/`` or ``:``.
* A typing error in the Python console opened the "Unexpected error" window.
* **Start Jupyter kernel** said that it had started, but nothing could reach it with
  ipykernel 7. It answers, and can be stopped and started again.
* ``pyathina cli new`` replaces no file that exists, ``cli import`` keeps complex values, and the
  headless alignment writes stacks of three or four layers as stacks.

1.34.0 — 12 December 2026
-------------------------

Changed
~~~~~~~

* **Fit XMLD map** works in the lab. It asks for **FoVRot** (filled in from
  the metadata), **Flip y-axis** (on) and **Flip x-axis** (off), turns the
  stack, saved as ``<stack>_lab``, and fits it. The map,
  ``<stack>_lab_xmld_angle``, shows the light's angle where each pixel's signal
  is largest, and its angles are the directions you see: the color wheel and
  the arrows need no rotation. **Map the angle of the** > **Smallest signal**
  maps the other end, 90° away. A new manual page explains it step by step:
  :doc:`how_to_xmld_map`.

  Until now the fit was ``K0 + K1*sin(2*(x + K2))`` on the camera's image. The
  curve is the same, but its phase is no direction (the signal is largest at
  45° − K2): **arrows and color wheels drawn from a** ``_xmld_phase`` **map
  showed wrong directions**, unless the arrows were set to clockwise with an
  offset of 45° on a stack turned to the lab. The arrow map says so now; fit
  the stack again.
* Pixels with nothing to fit are left out of **Fit XMLD map**: the empty
  corners a turn leaves, pixels with the same value in every layer, and those
  with fewer than three different light angles. They were each tried, which was
  slow, and counted as fit errors; a corner filled with zeros came out as a
  domain. With fewer than three different light angles the fit does not start.
* The **color wheel** has one option for its directions, **Colorwheel
  rotation**. The image frame, the lab angles on a camera image and **From
  metadata** are gone, as the XMLD maps are in the lab now. A wheel drawn for
  the camera's image before shows as it did.
* **Arrow map**: on the other maps of an XMLD fit, and on its stack, the
  arrows start with the angle map of that fit, not with the first angle map of
  the experiment. Arrows that lie along the light's angle stay along it when
  you choose another angle map.
* athina follows every flip and turn that its menus make of an image, in its
  history. **Fit XMLD map** starts with the turn that is left to the lab;
  XMC(L)D results, and stacks made from single images, keep how their images
  lay, and their FoVRot. When the history does not tell (after a console
  command that can turn an image, say), the dialog says so.
* **Rotate by FoVRot** asks before it turns an image that was flipped or turned
  before, such as the stack **Fit XMLD map** turned or its maps: it would leave
  the lab. Repeat Processing leaves out the datasets that are in the lab.

Removed
~~~~~~~

* **FoV rotation** in **Fit XMLD map**, which was added to the light's angles:
  it did not refer the map to the image's axes, since the camera's image is
  mirrored.

Fixed
~~~~~

* **The standalone Mac app did not show the tick boxes** in the lists of
  **Repeat Processing…** and **Clean Up Experiment…** and in the tables of
  **Quantify** and the STXM reference fit: only the first row had one, in the
  wrong place. In **Repeat Processing…** a click anywhere on a row ticks it now.
* On **Windows 11** the narrow number fields, such as the pixel drift in
  **Interactive XMC(L)D**, showed only their two arrows and no number. They are
  wider there now.
* **XMC(L)D** of a stack of two images (**X**) kept only the layer numbers of
  w1 and w2, not which images they were. The result's **History** names them
  now, with their place in the Data Browser or their files; so it does for
  **Split stack**, **Random sample** and **Combinations**. Results made before
  have to be calculated again to get the names. The images are named only when
  athina is sure of them: not in 4D data and what is made of it, nor after a
  console command that can move layers. There the layers are given, such as
  ``run[0]``.
* **History** says of which dataset a result was made ("of root/…").
* **Rotate image…** and **Rotate by FoVRot** turned an image the wrong way
  round when one of its axes, x or y, runs backwards (a negative step): the
  window shows it mirrored. They also refused axes in metres with a step of
  10 nm or less, and axes in single precision.
* **Rotate by FoVRot** could refuse an image on which a color wheel with
  another FoVRot was drawn ("different FoV rotation values"), and took the
  wheel's FoVRot for an image without one in its metadata. A wheel drawn for
  the camera's image with athina 1.25 to 1.33 turns with its image now, and so
  do the arrows of an arrow map.
* **Rotate by FoVRot** turned every chunk of 4D data by the FoVRot of the first
  stack combined. Chunks that differ in it are refused now: turn their stacks
  before you combine them, or split them.
* **Fit XMLD map** with a function of your own built on a cosine, such as a
  cosine with a second harmonic, missed the best fit on about one pixel in
  twenty. Finding it takes about twice as long. One with a logarithm or an
  exponential could stop the fit with the message ``'__import__'``.
* **Unpack to source** could write layers to the wrong datasets: from 4D data
  combined from stacks and all that is made of it, and after console commands
  that move layers. The names of the images go along with the layers now
  (``Reverse/DIM=2``, ``DeletePoints/M=2`` and the like); where athina cannot
  tell which image a layer is, it refuses. Layers that came from a chunk of 4D
  data go back into that chunk, not into the one shown at the moment.
* **Another window of the same stack** kept the old layers after **Flip
  stack**, **Remove**, **Restore** and **Unpack to source**. A command there
  then took, or removed, another image than the one it showed.
* Datasets with an x or y axis that runs the other way (a negative step) were
  put together row by row, so the second one was mirrored: in **Make stack**,
  **Append**, **Insert**, **Combine into 4D**, **XMC(L)D** and **Calculate**.
* **Flip stack** of 4D data turned one chunk over but the z axis of all, so
  that the layers of the other chunks got the wrong energies. **Rotate axes**,
  **Rotate by FoVRot** and **Overwrite** in **Rotate image…** turned only the
  chunk shown when the size stayed the same. All act on every chunk now.
* **Fit XMLD map** with fewer layers than its function has parameters says so,
  instead of making empty maps.
* Dragging a dataset into a folder that holds one of its name opened an
  "Unexpected error".
* Console: ``Concatenate/NP`` without a number joins along the last dimension,
  as in Igor: images side by side in y, stacks layer after layer. It joined
  them in x.

1.33.0 — 12 December 2026
-------------------------

Added
~~~~~

* **Repeat Processing…** (Image menu): the steps a dataset's history records
  (binning, resampling, Flip Stack, Rotate, Rotate by FoVRot, filters,
  Flatten background, Threshold, Edges) made again on other datasets, each
  into a new dataset beside it, so that the datasets chosen do not change.
  Each step calls what its menu command calls, with the recorded settings;
  steps that depend on more than their settings (a drift correction, fits)
  are shown greyed, with why. On complex datasets it repeats extracting a
  part (magnitude, phase…) and Remove phase ramp, and offers the complex
  datasets for them. Each new dataset's history records the steps as made
  on it (its sizes, layers, FoVRot, fits). It runs in the background, with
  **Cancel**.

Changed
~~~~~~~

* athina starts about a third faster: the fitting libraries (scipy's
  optimisation and peak finding) load when a fit or a calibration first
  needs them, not at every start.
* Processing every chunk of 4D data (**All chunks**) runs in the
  background: athina's windows no longer freeze while a chunk is worked on
  (a 5×5 median filter takes seconds a chunk), and **Cancel** answers at
  once, stopping after the chunk being worked on. No window takes clicks or
  keys until the run has ended, so no other command can start on the same
  data, and a result made from data that changed meanwhile (a drift
  correction that ended) is not applied over the change.

Fixed
~~~~~

* XMC(L)D combinations on a complex stack ended in an "Unexpected error";
  it now says, as the other XMC(L)D tools, that it needs intensities.
* Binning every chunk of 4D data recorded the layers, rows and columns
  binned in the wrong order in the dataset's history.
* Command keys (**A**, **Shift+B**…) no longer start their command behind
  an open dialog, such as a message or "Save changes?".
* Cancelling Flip Stack, Average, Average and delete, Rotate axes or an
  XMC(L)D calculation on every chunk of 4D data showed an "Unexpected
  error"; it now says it was cancelled and that the dataset is unchanged.
* The filters, background removal, Flatten, Threshold, Edges and Remove
  phase ramp, run on one layer of every chunk, read the layer shown once,
  before the run: a layer changed meanwhile no longer applied to the later
  chunks.

1.32.2 — 11 December 2026
-------------------------

Fixed
~~~~~

* **Menus on Windows and Linux:** menus the Data Browser shows on the
  second row only for lack of room go back to the top row when it is wide
  enough, also after you change or arrange the menus while it is narrow.
  While you arrange them, the keyboard no longer opens a menu.
* **Arrow map:** a message (an angle map of other pixels, too many arrows)
  stays when you draw on the window or open the dialog again; when the
  weight map is deleted, the note on the color wheel stays text, with its
  **Match the wheel** link. Finding the color wheel no longer copies the
  window's whole drawing.
* **Analysis** > Spectral PCA / Clusters, Robust PCA Background and
  Particle Analysis explain themselves in tooltips again, and a checkable
  menu entry (Draw ROI) shows what its button does.

1.32.1 — 11 December 2026
-------------------------

Fixed
~~~~~

* **Arrow maps follow the color wheel:** on a window whose color wheel
  shows lab angles on a camera image (mirrored and turned by FoVRot), new
  arrows take the same directions (Anticlockwise off, offset FoVRot); they
  kept the image frame before and disagreed with the wheel on the
  diagonals. The Arrow Map dialog says when the arrows and the wheel
  disagree, with **Match the wheel**. The angles and their block means
  were right; checked end to end, the arrows lie along the wheel's color
  of their value.

1.32.0 — 11 December 2026
-------------------------

Added
~~~~~

* **Set Equal Lateral Dimensions…** (Data menu): two or more images,
  stacks or 4D datasets selected in the Data Browser are cropped in place
  to the fewest rows (x) and columns (y) among them, from the start, the
  end or both ends. A table shows what each loses before anything changes;
  layers and chunks are kept, and the pixels that stay keep their x and y.
  A backup of each is kept only when ticked (the box remembers your
  choice).

1.31.1 — 11 December 2026
-------------------------

Fixed
~~~~~

* Opening **Spaces** no longer opens the Operations panel as well: a panel
  you closed stays closed until you open it again (**Window > Operations
  Panel**).

1.31.0 — 11 December 2026
-------------------------

Added
~~~~~

* **Arrange the menus (Windows, Linux):** right-click a menu's title to
  move it left or right, to the other row, or to hide it; **Arrange Menus…**
  drags them along the rows, between them and onto a **Hidden** shelf for
  the menus you don't use; **Reset Menus** brings back the menus as athina
  comes. The arrangement is kept, and when the second row is empty it goes
  away, so the Data Browser can show a single row of menus. File, Edit,
  Window and Help stay where they are; a hidden menu's commands keep their
  keys and stay in the command palette and the panels.

1.30.1 — 11 December 2026
-------------------------

Fixed
~~~~~

* **Menus on Windows and Linux:** the subject menus (Data, Image, Drift,
  View, Profiles, Magnetism, STXM, Analysis) have a row of their own at the
  top of the Data Browser, below File, Edit, Utilities, Window and Help. In
  one row the thirteen menus needed about 865 px with the Windows 11 style,
  so a Browser at its usual width hid the last ones behind ». Alt still
  goes to File. The Mac's menu bar is unchanged.

1.30.0 — 11 December 2026
-------------------------

Changed
~~~~~~~

* **Menus by subject:** the menu bar holds the commands by subject, between
  Edit and Utilities: **Data** (Make/Edit data), **Image**, **Drift**,
  **View**, **Profiles**, **Magnetism**, **STXM** and **Analysis**. They take
  the place of the Operations and Plot menus. A command that had only a
  button in a panel now has its entry too, with its key, greyed out when it
  does not apply. The panels stay, with their buttons and settings:
  **Window > Operations Panel** opens the Operations panel with its tabs,
  **Window > Panels** each panel on its own (Profilers, Drift Correction,
  Image Processing, Explore, Magnetism, STXM, Make/Edit Data, 1D and 4D Data
  Processing), and **Drift > Drift Correction Panel…** and **STXM > STXM
  Panel…** open the two whose settings matter most. **Clean Up Experiment…** moved to the File menu.

1.29.0 — 11 December 2026
-------------------------

New
~~~

* **Spectra in text files:** **Load** and drag and drop read text files of
  spectra (``.txt``, ``.csv``, ``.tsv``, ``.asc``, ``.xas``, ``.xmu``,
  ``.nor``, ``.ref``, and ``.dat`` files that are text, not Elmitec
  images). The first column is x; every other column becomes a 1D dataset
  of its own, named after the file and the column, ready for the graph,
  peak fitting and sum rules. The separator (tab, semicolon, comma or
  spaces) and a decimal comma are recognised; the line above the numbers
  names the columns, and units in brackets become the axes' units
  (:doc:`file_formats`). Load as stack loads spectra one by one, and a
  text file that holds no spectrum is named in the status bar while the
  other files load.

1.28.0 — 10 December 2026
-------------------------

New
~~~

* **Supported files at a glance:** the manual's File formats page opens
  with a table of every kind of file athina reads, what you get from it
  and how to open it (:doc:`file_formats`). It is made from the list the
  app itself uses, so the Import window, drag and drop, the file dialogs,
  Load matching and the manual can no longer disagree.
* **NeXus files** (``.nxs``) show in the Import window and load as HDF5
  files; HDF import profiles already took them as samples.
* **The Import window's note:** under the list, a note says what athina
  makes of the selected file and how it opens. Pointing at a greyed file
  says why it is greyed; an STXM scan's ``.xim`` images say to load its
  ``.hdr``. **All formats** opens the table of supported files.

Changed
~~~~~~~

* **File > Import**, beside Export, holds every way of bringing data in:
  **Import Window…** (⇧⌘I, which was Operations > Import), **Browse
  Experiment…**, **All Datasets of HDF5 Files…** (was Full HDF5 import),
  **HDF5 Import Profile…** (was Set HDF Import Profile) and **Supported
  Files…**, the manual's table.
* **Open Experiment…** opens Igor experiments too, as your experiment:
  ``.h5xp`` files (which File > Open Igor Pro .h5xp did) and now ``.pxp``
  files. **Save Experiment As…** takes ⇧⌘S.

Fixed
~~~~~

* The Import window's **Kind** column names STXM scans (``.hdr``);
  ``.ptyr`` files are "PtyPy reconstruction". The **Browse…** file dialog
  lists Igor waves (``.ibw``), which Browse… opens, and the Spectral PCA's
  I₀ dialog lists the same spectrum files as the STXM reference fit.

1.27.0 — 10 December 2026
-------------------------

New
~~~

* **Whole pixels** in drift correction: one tick above Automatic and Manual
  drift correction moves layers by whole pixels, as Igor athina's drift
  without sub-pixel shifts. The shifts found are rounded to the nearest
  pixel and the values are copied, never interpolated, so every layer
  keeps its noise and sharpness. It applies to automatic and manual
  corrections and to **Apply saved**; rotation, scale and skew are off
  while it is ticked. It takes the place of manual drift's **Subpixel
  correction** (unticked, that becomes a ticked Whole pixels).
* **Flatten, Divide:** Flatten's new **Background** choice divides each
  layer by its background scaled to mean 1, as Igor athina's
  multiplicative flatten, for illumination that varies across the image.
  Pixels where the background is 0 or less become NaN, and a layer whose
  background has a mean of 0 or less is refused. **Subtract** works as
  before.

1.26.0 — 10 December 2026
-------------------------

New
~~~

* **athina's icon** is an owl, Athena's bird. The Mac, Windows and Linux
  apps have it, and so do athina's windows, the Dock and the taskbar when
  athina is started with ``pyathina`` (Python's icon showed there).

Changed
~~~~~~~

* **Duplicate** (⌘D, or **Make a copy**) copies every dataset selected in
  the Data Browser, not only the current one; the copies are selected
  after, and backups are left out. The menu says how many: **Make 3
  copies**.
* **Unpack to source** works with complex stacks. A real source given
  complex layers becomes complex, as in Igor athina; the question says
  which sources do.
* **Rectangular areas** take every pixel the rectangle touches, as **ROI
  stats**, **Crop**, **Partition** and Igor athina's Z profile do. They
  took only the pixels whose centres lie inside, about a row and a column
  fewer, so a Z profile's sum did not match ROI stats. This holds wherever
  a rectangle drawn on the image is an area: the Z profile and its
  comparison, the t profile and t–z map, Sum rules and spectrum-set areas,
  the angle histogram, Spectral PCA, and STXM's I₀ and reference fit. A
  rectangle drawn on pixel edges takes the same pixels as before; circles,
  ellipses and polygons still take the pixels whose centres lie inside.
* **t–z map, Sum:** a layer and chunk with no value in the region is NaN,
  as with Mean; it was 0, which looked like no signal.
* **Profile Width** (line, XPS and plane profiles): the tooltips and the
  manual give Igor athina's widths. Its line profile's Sampling w and its
  iXPS Width w average 2w + 1 lines, so they are Width 2w + 1 here; its
  plane profile's Width is the same.

Fixed
~~~~~

* **Z-profile with NaN pixels:** a pixel without a value in the area (an
  empty corner of a rotated image, say) made the profile NaN on every
  layer. The mean and the sum now leave such pixels out; a layer with no
  value in the area shows NaN. The t profile already did.
* **Export graphics:** a color wheel kept its size in points, so in a
  figure smaller than the window (8 cm wide, say) it covered half the
  image; it now keeps its share of the image, as the window shows it. A
  scale bar's label, wider than its bar near the edge, was cut off by the
  edge; it now moves inside.
* **Transient stacks:** one that was processed, drift corrected say,
  stayed when its window closed, and so did its backup. Both now go;
  renamed, or copied with Duplicate, it stays.

1.25.0 — 10 December 2026
-------------------------

New
~~~

* **Color wheel for lab angles on a camera image:** the wheel's dialog
  has **Directions**: the image frame, as before, or lab angles on the
  image as the camera took it, mirrored and turned by FoVRot (taken from
  the dataset's metadata with **From metadata**). A value φ then lies
  along FoVRot − φ, and the wheel is drawn so. The dialog shows the wheel
  as it will be drawn, with its values marked. See :ref:`drawing`.

Fixed
~~~~~

* **Rotating, resampling and binning a map of angles** averaged its
  angles as numbers, which mixes them across the wrap: axes at +89° and
  −89°, 2° apart, came out near 0° where they met. A map whose units are
  degrees or radians, as an XMLD phase map, now keeps its angles:
  ``Rotate (meta)``, ``Rotate image…`` and ``Resampling`` take each
  pixel's angle from the nearest source pixel, and ``Binning`` takes the
  circular mean of each bin (over 180° for an XMLD phase map, a whole turn
  for other angles).

1.24.1 — 10 December 2026
-------------------------

Fixed
~~~~~

* **Arrow map:** zoomed in, a change such as ``Show grid`` or a new grid
  offset left the old arrows on the screen, shifted, so that they seemed
  to move and turn, and the grid did not show. The blocks were averaged
  again each time; the screen now shows the new arrows.
* **Arrow map** on the Mac: the dialog squeezed its rows (spin boxes at
  half their height, flat buttons, the colour as an empty box), and
  ``Show grid`` and ``Anticlockwise`` lost their last letter. The status
  now has room for its lines, in short ones; its tooltip has it all.
* **Arrow map:** ``Centre`` locked the grid's offsets. It now sets them
  once, and they stay yours to change.
* **Arrow map:** a saved graph or the experiment's layout, recreated in a
  window whose arrow map dialog was open, left the dialog showing its
  previous settings; its next change brought those back.

1.24.0 — 10 December 2026
-------------------------

New
~~~

* **Arrow map grid:** the grid of blocks can start where you choose
  (``Offset x`` and ``y``, in pixels) or be centred, the pixels left over
  split evenly between the sides; ``Show grid`` draws the block borders on
  the image. See :ref:`arrow-map`.

Fixed
~~~~~

* **Arrow map:** small blocks of a large image drew nothing: at most 40 000
  arrows were drawn, fewer than 4 px blocks of a 1024 × 1024 image make
  (65 536). Now up to 300 000 are, and many arrows draw much faster.
* **Arrow map:** with ``One colour`` chosen, Enter in a field opened the
  colour dialog. Enter now only sets the value.
* **Arrow map:** View All (the view's auto range) took in a margin around
  the arrows, beyond the image.

1.23.0 — 10 December 2026
-------------------------

New
~~~

* **Arrow map** (Magnetism > Domains): an angle map as arrows on its image
  window, one per block of N × N pixels (4, 8, 16, 32…), each the circular
  mean of its block, so that 179° and −179° average to 180°. Double arrows
  for a 180° period such as the XMLD phase, arrows for 360°; weighted by
  the XMLD amplitude, shorter or hidden where a block is mixed. The block
  means can be saved as datasets or a CSV file, and the arrows copied to
  the drawing layer. See :ref:`arrow-map`.

1.22.0 — 9 December 2026
------------------------

New
~~~

* **Align in Interactive XMCD:** w1 and w2 side by side with a crosshair
  each. Put both on one feature (drag, or click it) and **Apply shift**
  moves w2 so that they meet, to a fraction of a pixel; the arrow keys
  refine it. See :doc:`basics/xmcd`.

Fixed
~~~~~

* **Data Browser:** a dataset or folder dragged out of a folder could only
  go back to root on root's own row. Dropping it on a dataset now puts it in
  that dataset's folder, and dropping it on the empty area below the list
  puts it in root.
* **Manual drift:** the crosshair appears in the middle of what the window
  shows; it was placed in the middle of the image, out of sight when zoomed
  in elsewhere.
* **Interactive XMCD:** Manual drift (⇧D) left a crosshair there that
  nothing could remove, as the Drift panel's tools are off for that window.
  It no longer starts there; the panel says the window has its own drift
  (the arrow keys move w2). **Apply saved view** (S) failed in it with an
  error; it applies the view now, also with the visible windows.

* **Unpack to source** refused every source whose axes differ from the
  stack's ("Source 'w34' has incompatible x-axis coordinates"), as images
  of scans at other positions do: a stack takes the axes of its first
  image. The layers now go back pixel for pixel and each source keeps its
  own axes, as in Igor athina. **Insert** and **Append** take such images
  too; they still need the stack's size and axis units.

1.21.0 — 8 December 2026
------------------------

Changed
~~~~~~~

* The **Waves** tab of the Operations window (Igor's Data menu) is now
  called **Make/Edit data**, in the Operations menu too.

New
~~~

* **Complex curves.** A complex 1D dataset (a complex Igor wave, ``Make/C``
  or an FFT in the console) opens in a curve window with a **Show as** box:
  **Real + imaginary** (the default, as in Igor, the imaginary part dashed),
  **Real**, **Imaginary**, **Magnitude** or **Phase**. The 1D tools take the
  part shown and name their results after it; the Data Browser draws both
  parts. See :ref:`complex-curves`.
* **Complex Igor waves** load as they are from ``.ibw``, ``.pxp`` and
  ``.h5xp`` files: complex images and curves, complex integer waves too.
* **Exporting complex data:** **Export > Image/stack…** writes the part the
  window shows (TIFF holds real values; the file's metadata says which
  part), and **Profile as TXT…** writes a complex curve's real and
  imaginary parts as two columns, as Igor's Save does.
* **Igor console:** ``FFT`` gives complex results (``/OUT=1``, Igor's
  default) and takes ``/PAD``, ``/RP``, ``/RX``, ``/Z`` and all of Igor's
  ``/WINF`` windows; ``IFFT`` inverts it; ``WaveStats /C`` takes the real
  or imaginary part, the magnitude or the phase; ``MatrixOp`` keeps complex
  results complex; ``ModifyImage imCmplxMode`` and ``ModifyGraph
  cmplxMode`` choose what the windows show. The same commands were run in
  Igor Pro 9.05: FFT, IFFT, WaveStats and MatrixOp give Igor's results.

Fixed
~~~~~

* A complex wave in an Igor ``.h5xp`` file opened as a real image with
  twice the rows (its real and imaginary parts interleaved). It opens
  complex now.
* The console's ``FFT`` now follows Igor's definitions. Its phase
  (``/OUT=5``) had the opposite sign (numpy's convention); a real 2D wave's
  transform halved the columns instead of the rows (4×6 gave 4×4, Igor
  3×6); ``/ROWS`` and ``/COLS`` transformed the other dimension; the
  ``/WINF`` windows were numpy's (N − 1 in place of N); and ``/OUT=6`` and
  ``7`` divided by N instead of doubling \|F\|² away from zero and the
  Nyquist frequency.
* The **Make/Edit data** dialogs and the Igor console failed on datasets
  whose names hold ``:``, as datasets loaded from an HDF5 or PtyPy file are
  named after their path ("no data folder named 'scan.ptyr'"). A quoted
  name now means the dataset called so. The Redimension table showed such
  names as "re…" and cut off its Reshape column: names now keep their start
  and end, with the whole name as a tooltip.
* The Operations window covered the whole screen at every start once it had
  been zoomed (**Window > Zoom**, or a double-click on its title bar). Panels
  now come back at their own size, and a zoomed size is no longer taken as
  their size.

1.20.0 — 8 December 2026
------------------------

New
~~~

* **Tools on complex data.** Averaging, binning, resampling, rotation,
  normalising, FFT, Calculate, crops, layer and chunk tools and the
  linear filters keep complex values (interpolating and filtering the real
  and imaginary parts). Drift correction finds the drift on the magnitude
  and moves both parts. Profiles, ROI stats, segmentation, particle
  analysis and the angle histogram take the part the window shows, named
  after it; threshold, edges, flattening, background removal and the
  median and bilateral filters do too, into a new dataset. See
  :ref:`complex-data`.
* **Remove phase ramp…** (Show as box, right-click a complex image): removes
  the phase ramp and offset, or the offset only, of each layer, fitted to
  the whole image or to the ROI.
* **Calculate** knows ``real``, ``imag``, ``conj`` and ``phase``.
* **Waves** tab (Operations window): Igor Pro's Data menu. Make,
  Duplicate, Concatenate, Split, Redimension, Rotate, Insert and Delete
  points, Compose expression (with Test), Unwrap, Change scaling, Rename
  and Kill, each in a dialog like Igor's that shows its command and runs it
  in the Igor console (**Do It**, **To Console**, **Copy**). See
  :ref:`waves-tab`.
* **Igor console:** ``Make/C`` and ``Redimension /C /R`` make complex and
  real waves, and ``Unwrap`` and ``SplitWave`` are new.

1.19.0 — 8 December 2026
------------------------

New
~~~

* **Complex datasets.** Values stored as complex numbers stay complex, as
  in Igor Pro, and their image window has a **Show as** box: the
  magnitude (the default), the real or imaginary part, the phase (on a
  cyclic colour table, in radians or degrees, unwrapped if you like), or
  colour, with the phase as hue and the magnitude as brightness. A colour
  wheel in the corner is the key. **Extract to dataset…** makes real
  datasets of these parts, and **Combine as complex…** (Data Browser) makes
  a complex dataset of two real ones. Tools that need real values say so
  and point to Extract. See :ref:`complex-data`.

Changed
~~~~~~~

* **PtyPy reconstructions** (``.ptyr``) and other complex HDF5 datasets
  open as one complex dataset each. They opened as two real datasets, an
  amplitude and a phase.

1.18.0 — 8 December 2026
------------------------

New
~~~

* **STXM scans from SoftiMAX** (STXM_Control's ``.hdr`` header with its
  ``.xim`` images) open in athina: images, focus scans and energy stacks,
  with Sample X and Sample Y in µm and the layers at the header's energies
  in eV, ready for the STXM tab. Load the ``.hdr`` file, or the folder of a
  stack; a stack that was stopped loads the images recorded. See
  :doc:`file_formats`.
* **Raw SoftiMAX ptychography scans** (``ptycho_<nr>.hdf5`` with its
  ``_eiger.hdf5``) open as a transmission map: the total counts of each
  Eiger frame at its measured position, on a regular grid in µm. They
  opened as ``eiger_integrals``, an image the beamline leaves empty (NaN).

1.17.1 — 8 December 2026
------------------------

Changed
~~~~~~~

* **Fit XMLD map** solves sin² and cos² models exactly too, such as
  ``K0 + K1*sin(x + K2)^2`` or ``K0 + K1*cos(x - K2)^2``, as it does the
  default ``K0 + K1*sin(2*(x + K2))``: every model that is K0 plus K1
  times a sine wave of 2x with its phase set by K2, however written, gets
  the best fit at every pixel by linear least squares, with no starting
  values. These models were fitted iteratively, more slowly, from starting
  values meant for the default model.

Fixed
~~~~~

* **Fit XMLD map** could stop at an edge of the K2 range on pixels it
  fitted iteratively, because a K0 bound or the K2 bounds ruled out the
  exact fit, leaving a χ² up to 63 times the best possible in a test.
  These pixels also start from the exact fit moved inside the bounds now.

1.17.0 — 8 December 2026
------------------------

New
~~~

* **Export graphics** (**⇧⌘E**, **File > Export > Graphics…**, or
  right-click an image): the image window as a figure for publications, as
  Igor's Save Graphics does. Choose the size in cm, inches or points,
  whatever the window's size on screen, the resolution in dpi and the text
  size in points; with **Square pixels** the height follows the width and
  the area in view. PNG, TIFF and JPEG, or PDF and SVG with text and lines
  as vectors. Image pixels stay sharp blocks, also in viewers that smooth
  pictures. See :ref:`export-graphics`.
* **⇧C** applies the grabbed window settings (**Apply settings**) to the
  image window in front.

Changed
~~~~~~~

* Right-click an image > **Export…** was pyqtgraph's own export, at the
  window's size in screen pixels, so a close-up in a small window came out
  tiny. It is now **Export graphics…**.
* **S** applies the saved view and **⇧S** saves the view (**Apply view**
  and **Save view** in Operations > Explore datasets); they were the other
  way round. Keys you set yourself in **Keyboard shortcuts** stay as they
  are.
* **Grab default** (Operations > Explore datasets) keeps only the display
  range (H\ :sub:`low` and H\ :sub:`high`) with its **Lock** tick, the
  colormap, **1:1** and **Tight**; it no longer keeps the window size or
  the contrast mode. **Apply settings** gives these four to the active
  window, whatever image it shows; it no longer resizes the window. New
  windows are not changed by a grab: they open with the defaults in
  **Preferences**.

Fixed
~~~~~

* **Grab default** replaced the display defaults of **Preferences**, so new
  windows lost the **Colormap**, **Show histogram** and **Lock image aspect
  ratio** chosen there.

1.16.1 — 8 December 2026
------------------------

Fixed
~~~~~

* **Copy** (⌘C, or the Copy button of an image window) could leave a
  white strip between the axes and the image, wider the smaller the window
  (a copy is painted 2 to 5 times larger than the window). The axis lines
  now lie on the image's edge, as in Igor, in the image windows and the
  other windows that show images (plane profile, FFT filtering, particle
  analysis, image rotation, PCA background, spectral PCA, RGB composite,
  saved profiles).
* **Fit XMLD map**: on the Mac the **Fit angles** line was cut off at the
  top and bottom when it took two lines (for example −77, −47, …, 103° with
  a FoV rotation of 13°). It is now on one line, and wraps only in a
  dialog too narrow for it, without widening the dialog.

1.16.0 — 7 December 2026
------------------------

New
~~~

* Right-click an image > **Show source data**: the Data Browser comes to
  the front (also when it was minimized) with the image's dataset
  selected, the folders on the way to it opened and its row scrolled into
  view. It works from every window of an image, 4D data included, and
  clears a name filter that hides the dataset.

Changed
~~~~~~~

* **Inspect XMLD fit** no longer opens a window with a copy of the phase
  map. It puts cursor A on the image of the fit in front, else on the
  phase map, and the **Interactive fit of <dataset>** window shows the
  measured points and the fitted curve of the pixel under the cursor, with
  the pixel and the fitted parameters in a line above the graph. **Save**
  adds the points and the curve to the Data Browser, each with where the
  fit comes from and its parameters. Closing the window removes the
  cursor, and removing the cursor closes the window.

Fixed
~~~~~

* **Inspect XMLD fit** read the fit's values from any dataset that keeps
  the fit's record. A dataset made from one of the maps, such as a saved
  view or a partition, could be taken for that map, and the inspection
  stopped ("all input arrays must have the same shape"). A map changed in
  place after the fit was read with its new values. The values now come
  only from maps as the fit saved them; the other datasets still tell
  which fit to inspect.

1.15.0 — 7 December 2026
------------------------

New
~~~

* Linked image windows (**Plot > Linked view**) say so at the right end of
  their toolbar: **Active/L** on the active window of the pair, **L** on
  the other.

Fixed
~~~~~

* **Drift correction** with **Correlation** (the default) measured drifts
  too short: both regions were weighed by the same window, which pulls the
  match towards no shift. A drift of 4 px came out as 3.87 px, and on
  images with large domains most drifts were more than half a pixel off
  (up to 5 px with a vignette that stays put). At every shift the regions
  are now compared only where they overlap: on the same images the median
  error is 0.02 px, and 0.1 px with the vignette.
* **Drift correction** with **Correlation**: pixels without a value (NaN),
  such as the corners a rotation leaves empty or a dead area, were
  compared as the median of the region. They stay in place on every
  layer, so they pulled the match towards no shift: on images of domains
  the median error was 0.17 to 0.47 px, and up to 40 % of the drifts were
  more than half a pixel off. They are now left out: the median error is
  0.03 to 0.05 px, and no drift is half a pixel off.
* **Fit XMLD map** reported every amplitude below 0.001 as 0.001, as on
  normalized data: the default constraints held ``K1 > 1e-3``, which Igor
  athina has to keep its iterative fit away from 0. The exact fit needs no
  such floor, and the default is now ``K1 >= 0``. Type ``K1 > 1e-3`` under
  **Constraints** to have the floor again.
* **Baselines**, automatic **Voigt** and **Planck**: both curves were
  divided by their largest value at the fitted points, so with the peak
  left out of the fit (masks or a subrange) the baseline came out at
  another height everywhere else (397 too low under a Voigt 510 high). The
  Planck fit also could not change its temperature, so it fitted only
  curves with T = 1. Both now fit such curves exactly.
* **All chunks** of a 4D dataset is kept in the experiment file; reopened,
  processing went back to the chunk shown.
* A second window of an image showed the first window's drawing, and a
  color wheel or text deleted in one window went from the other too. The
  image's drawing now shows in the first window open on it; another window
  starts empty and draws apart. Its drawing is saved with the experiment's
  windows and in saved graphs (the experiment now restores every image
  window, not one per image).
* Console (Igor Pro emulation), checked in Igor Pro 9.05:

  - ``WaveStats``: ``V_minloc`` and ``V_maxloc`` of a wave of two or more
    dimensions are the X of the point in the wave taken as one dimension,
    as in Igor (they were the X of its row); with ``/RMD``,
    ``V_startRow`` to ``V_endChunk`` give the block (they gave the whole
    wave); places of dimensions a wave lacks are NaN; ``/M=1`` sets the
    higher moments to NaN (they kept the last wave's); and ``M_WaveStats``
    has Igor's 33 rows, with the confidence interval of the mean
    (``/ALPH``).
  - ``Secs2Date`` gives dates from the year −32768 to 32767, as Igor; it
    gave an empty text before the year 1 and after 9999. ``Secs2Time``
    never rounds a fraction up into the next second (59.996 s with 2
    digits is 00:00:59.99, not 00:01:00.00) and keeps the sign of every
    negative time.
  - ``ImageTransform`` on a 1D wave says so (a Python error before), and a
    range with a NaN point names its wave in the error.

Changed
~~~~~~~

* The **Gaussian** of **Filter** and **Flatten** is Igor's
  ``MatrixFilter gauss``, as in Igor athina, and gives Igor's results,
  edges included. Its width follows from the matrix size: the weights fall
  to 0.254 of the centre at the edges of the matrix, a sigma of
  0.302 (n − 1) pixels. Filter used a sigma of 1 pixel whatever the size
  (wider than Igor's at 3×3, narrower above), and Flatten one about half
  as wide as Igor's, so the results of both change. **Sigma / strength**
  now sets only **Bilateral** and **Unsharp**.
* In the console, ``MatrixFilter`` and ``ImageFilter`` ``gauss`` use the
  same kernel instead of a binomial one. ``/N`` must be from 3 to 333, as
  in Igor, and odd for ``gauss``: with an even ``/N`` Igor moves the image
  by a pixel.

1.14.1 — 5 December 2026
------------------------

Fixed
~~~~~

* **Domain segmentation** (Signed, with Fill holes): a hole inside a
  negative domain that itself lies inside a positive one is negative, the
  sign of the domain around it; it came out positive. Each hole now takes
  the sign of the domain that surrounds it.

Changed
~~~~~~~

* **Rotate** needs less than half the memory: 36 MB at the peak for a
  17 MB result instead of 92 MB. Finding the pixels outside the image took
  four arrays of the result's size, and each layer was turned into a copy
  first. The rotated images are the same.

1.14.0 — 5 December 2026
------------------------

New
~~~

* **Saved graphs**, like Igor's window recreation macros: the disk icon of
  an image window (before the **Active** badge), or **Plot > Save graph…**,
  keeps the window under a name: its colour table, zoom and pan, display
  range (levels, Auto or µ±3σ, Lock, Hist, 1:1, Tight), layer, drawing,
  size and place. athina offers the names Graph, Graph0, Graph1, …, or type
  any name; a name in use (case does not count) replaces that graph, after
  asking. **Plot > Saved graphs** lists them; choosing one opens a new
  window of its dataset as it was saved. A drawing belongs to its dataset,
  so when the dataset's drawing changed since, athina asks whether to put
  the saved one back. Saved graphs are saved with the experiment; **Plot >
  Saved graphs > Delete** forgets one (:ref:`saved-graphs`).

1.13.5 — 5 December 2026
------------------------

Changed
~~~~~~~

* The colormap menu of image windows (right-click on the colour bar) has
  matplotlib's colormaps, by family (Sequential, Diverging, Cyclic,
  Qualitative, Miscellaneous and others), in the Mac app too. pyqtgraph
  lists them only when matplotlib is installed, which athina did not
  require: they were there when athina ran in a Python that had matplotlib,
  and missing from the app. athina now requires matplotlib (the app grows by
  about 60 MB) and reads the colormaps without loading matplotlib's plotting
  module, which would build matplotlib's font cache the first time, a pause
  of about 11 s when the first image window opened.

1.13.4 — 5 December 2026
------------------------

Fixed
~~~~~

* On the Mac athina no longer quits when it shows the wait cursor: **FFT**
  (Shift+F) in an image window did so every time, and **Save experiment**,
  **Load files matching a pattern**, an operation run on every chunk of 4D
  data, **Average chunks**, **Sum chunks**, the **t–z map** and **Particle
  analysis** could, as could the four-way arrow over a drawn shape. Qt
  6.11 draws these cursors from pictures that carry a colour profile and
  handed macOS a colour space it had already released. athina now makes
  them from the same pictures without the profile; they look the same.

1.13.3 — 5 December 2026
------------------------

Fixed
~~~~~

* **XMCD sum rules** without spectra: the XMCD graph no longer shrinks its
  scale by itself, down to about 1e-305, where turning the scroll wheel
  over it gave the error "Cannot set range [nan, nan]". The graph fitted its
  range to its empty labels (L₃, L₂, p and q), which keep their size on the
  screen, so every update made the range smaller. The graphs with spectra
  are as before.

1.13.2 — 5 December 2026
------------------------

Changed
~~~~~~~

* A power of a power typed without brackets, such as ``w1^w2^2``, is no
  longer taken one way without a word: Igor reads it as ``(w1^w2)^2`` and
  athina read it as ``w1^(w2^2)`` (athina gave 512 where Igor gives 64, for
  2, 3 and 2). The image formulas (**Calculate**, **Interactive**), the
  **Fit XMLD map** function and its constraints, and the **Expression** of
  a curve now ask for the brackets. The **Expression** of a curve takes
  ``^`` for a power, as the image formulas do (only ``**`` worked).
* Formulas know ``ln``, the natural logarithm, and their hints say which
  logarithm ``log`` is: in the formulas it is the natural one too, as in
  Python (``log10`` is base 10), while in Igor, and in athina's console,
  ``log`` is base 10. No value changes.

Fixed
~~~~~

* **Rotate** by 90°, 180° or 270° keeps every pixel: a row or column at the
  border came out empty (NaN), 1010 pixels of a 1010 × 1010 image turned by
  90°.
* A pixel without a value (NaN) stays a local gap when an image is moved,
  turned or resampled. With **Interpolation** set to cubic (**Preferences >
  Processing**), drift correction by **Correlation** or **Phase** turned a
  whole layer NaN when it held a single NaN pixel, such as after a
  normalization or a rotation; cubic **Resample** stopped with "Array must
  not contain infs or nans". A shift by whole pixels no longer widens a gap.
* **FFT** and the **FFT filter** show the transform as the image is shown
  when the image's x or y coordinates run downward: it was mirrored, so
  stripes seemed to run the other way. The filtered image has no value
  where the image had none (those pixels came back as numbers).
* The **Shirley** background (**XPS background**, and **Shirley (data)** in
  peak fitting) is the same whatever the size of the numbers. Its iteration
  compared the change of the background with the tolerance as it was, so a
  spectrum of small values, such as one normalized to 0.01, stopped after
  one step, "converged", up to 36 % of the background's step off (0.16 %
  for a spectrum normalized to 1; counts were right). The tolerance is now
  the change relative to the step.
* **Peak fitting**: the table's **FWHM** and **area** are right for lines
  much narrower than the fit range (a line 0.3 wide in a range of 1200 was
  shown 13 % too wide, its area 1.4 % off, which **Quantify** then used;
  **Fit maps** took their areas on a coarser grid still, and now take them
  as the table does), and the **Doniach–Šunjić** line is no longer up to
  0.1 % of its height off at its top.
* **Z profile** with **Compare**: the comparison takes the same pixels as
  the profile (those whose centres lie in the area) and works for circles
  and polygons too. It took every pixel a rectangle touches (30 where the
  profile took 20, for a rectangle of 5 × 4 pixels), so for the same data
  its sum was larger than the profile's. The saved record of a rectangle
  names the pixels the profile took.
* Elmitec ``.dat`` files without a field of view, such as LEED images,
  have the pixel numbers 0, 1, 2, … as their x and y, as other files
  without scales:
  they ran from 0 to the size, so pixel 512 of 1024 was at 512.5 px.
* **Baseline**, automatic **arc hull** with **Negative peaks**: ticking
  **Negative peaks** changes the sign of **Arc depth**, as in Igor's
  Baselines, so the baseline keeps bending towards the data. With the depth
  left as it was, the baseline bent away from the data, further off the
  larger the depth.
* **Particle analysis**: a particle around a pixel without a value has a
  mean intensity (it was NaN).

1.13.1 — 5 December 2026
------------------------

Changed
~~~~~~~

* **Fit XMLD map** has the **FoV rotation** of athina for Igor again (0 by
  default): added to every angle, so the phase map is referred to the
  image's x axis. **Fit angles** shows the angles with it. The option
  **Multiple initial values** is gone, since no fit needs it (see Fixed), and
  the constraints are headed **Constraints**.

Fixed
~~~~~

* **Line profiles**, the plane profile and XPS profiles read the image up to
  its border and nothing beyond it. Points of the line, or of its width,
  outside the image counted as 0 in the mean: a profile three pixels wide
  along the edge of an image came out a third too low, five pixels wide two
  fifths too low, and a line drawn to the edge of the image fell to 0 at its
  ends. Beyond the image a profile now has no value (it is not drawn).
* **Domain segmentation**, signed, with **Fill holes** (the default): a
  negative domain inside a positive one stays negative. Filling the holes of
  the positive domains made it positive, so it was left out of the negative
  domains and their pixel counts.
* Drift correction by **Registration** measures a drift of more than a few
  pixels. It started from no shift and, with rotation (or scale and skew)
  allowed, could end in a wrong correction without an error from about
  10 pixels of drift (8 with scale and skew), leaving the layers as far
  apart as before. It now starts from the shift phase correlation measures.
* **Fit XMLD map** fits each layer at its own angle when the angles are not
  evenly spaced. It took the first angle and the mean step of the stack's
  angles and fitted evenly spaced ones instead (a stack at 0, 45, 60, 90,
  135 and 180° got a phase 7° off). The dialog's new **List each angle**
  takes one angle per layer, ticked with the stack's own angles when they
  are not evenly spaced, and **Fit angles** shows the angles the fit uses.
* **Fit XMLD map** with a model it does not solve exactly (the default and
  the other sine and cosine of 2x are) could end in a local minimum on some
  pixels, a far worse fit than the best one: on one pixel in eight for a
  model with a second harmonic in a test. Each pixel is now also fitted from
  the exact fit of K0 + K1·sin(2(x + K2)), which found the best fit of 25
  starts spread over the phase on every pixel of five models.
* Drift correction by **Feature registration** with **Allow rotation** but
  not **Allow scale** fits a rotation alone: it also fitted a scale (up to
  0.1 %, about half a pixel at the corners of a 1024-pixel image).

1.13.0 — 5 December 2026
-------------------------

New
~~~

* **Tabs in the Operations window** (**Preferences > Workspace**) chooses
  the tools that **Operations > Operations window (all tabs)** shows; 1D data
  processing and 4D data processing can be tabs there too. STXM, 1D and 4D
  data processing are out unless chosen, and a tab left out still opens on
  its own from the **Operations** menu (:doc:`user_guide`).
* **Console**, Igor Pro emulation: the functions ``PadString``,
  ``RemoveListItem``, ``FindListItem``, ``poly`` and ``binomialNoise``, and
  ``SetRandomSeed``, which gives the same ``gnoise``, ``enoise`` and other
  noise again for the same seed (:doc:`console_guide`).
* **Console**, Igor Pro emulation: ``MatrixOp`` multiplies matrices
  (``a x b``), takes dot products (``a . b``) and transposes (``a^t``,
  ``a^h``), and has many more of Igor's MatrixOp functions: ``inv``,
  ``det``, ``Trace``, ``chol``, ``expm``, ``identity``, ``outerProduct``,
  ``kronProd``, ``backwardSub`` and others for matrices, sums, means and
  extremes of each layer, row and column functions such as ``maxCols``,
  ``normalizeCols``, ``catCols`` and ``subRange``, and point-by-point ones
  such as ``powR``, ``replaceNaNs`` and ``within``, with ``/KCLS``, ``/P``
  and ``/S`` (:doc:`console_guide`).

Changed
~~~~~~~

* **The manual is on GitHub**, at `evangelosgolias.github.io/pyathina
  <https://evangelosgolias.github.io/pyathina/>`_, where **Help > athina
  Manual** and **What's New in athina** open it; its old address on GitLab
  sends each page there. GitHub also runs athina's tests for every change,
  and **Help > Report a Problem…** opens a new issue there (it opened one on
  GitLab).

* athina's page on GitHub, GitLab and PyPI (the README) is short: what
  athina is, how to download and install the app (and get past the warning
  macOS or Windows shows the first time) or install athina with pip, and
  links to the manual. The app is under **Assets** on `athina's newest
  release on GitHub
  <https://github.com/evangelosgolias/pyathina/releases/latest>`_, also
  linked from :doc:`getting_started` and :doc:`standalone_app`. The app
  for macOS is made for Macs with Apple silicon only; on a Mac with an Intel
  processor, install athina with pip.
* The examples of the command line and of headless alignment are in
  :doc:`scripting`.

Fixed
~~~~~

* **Scripting**: an operation refuses a parameter it does not take and
  names those it takes (``session.apply("bin", "image", Z=2)`` binned with
  the defaults), and names the one it needs when it is missing.
* The command line (``python -m pyathina cli``) says in one line what is
  wrong, a dataset or file that is not there or a parameter an operation
  does not take, instead of showing a Python traceback.
* **Restart now** after an update, in the Mac app, no longer starts athina
  as a second app with a second icon in the Dock: athina starts again once
  the one that quit has gone, in its own icon. athina 1.12.0 and earlier
  still restart the old way, so the first time athina starts from an update
  one of them installed, it quits at once and starts the app again by
  itself, in its own icon (it takes a moment longer, once).
* A **Spaces** view no longer shows an empty panel window: the window of a
  tool opened on its own whose tool went back into the Operations window
  while the view hid it.
* **Apply saved drift correction** moves each layer back as the drift
  correction did. The matrices that drift correction by **Correlation**
  (athina's default) or **Phase** saved in a dataset had the opposite sign
  of a correction, so applying them to another stack doubled its drift
  instead of removing it; corrections saved before keep working, put right
  when applied. **Registration** and **Feature registration** frame to frame
  also corrected the layers after one they had to measure by phase
  correlation the wrong way. The shifts drift correction saves now mean the
  same with every method (what each layer was moved by; Registration and
  Feature registration saved the opposite), as do those headless alignment
  writes with ``--save-shifts`` and ``--save-transforms``.
* Drift correction by **Phase** measures the drift. It compared the region
  as if its opposite edges met, and since the edges do not move with the
  sample, it often found little or no drift: in a test of 2320 drifted
  layers (smooth and real PEEM images, noise, uneven illumination,
  inverted contrast) it was more than half a pixel off for 69 % of them,
  now for 14.5 %, mostly the noisiest (**Correlation**: 27 %). It now
  leaves the edges out (the periodic plus smooth decomposition) and
  evens out the spectrum only partly, so neither noise nor an
  illumination that stays put takes over; a layer with inverted contrast
  is still found. It takes about three times as long (85 ms for a whole
  1010 × 1010 image). **Registration** and **Feature registration**, which
  measure a layer by phase correlation when they cannot register it, and
  drift correction with several regions gain the same.
* An image whose line was hidden to be shown again (**Line ROI** unticked,
  or its plane profile closed) no longer stops **STXM > Reference fit**,
  **Spectral PCA**, an angle histogram and other tools reading the image's
  selection with "Line ROI is not visible": the hidden line is no selection
  until it is shown.
* **Console**, Igor Pro emulation: ``WaveExists`` gives 1 for a wave that
  exists (it gave 0 for every wave) and 0 for a name no wave has, as in
  ``WaveExists($name)`` (which stopped with an error). ``Secs2Time`` gives
  elapsed times with formats 4 and 5 (``Secs2Time(30*60*60+45*60+55, 4)``
  is 30:45) and fractional seconds with 3 and 5; ``Secs2Date`` takes its
  separator for format -2 (it went to -1), adds the day of the week to
  format -1, and gives an empty text for a time it cannot show. New
  ``date2secs(year, month, day)``. ``RemoveEnding`` removes a letter with
  its accent (or an emoji) whole; ``SortList`` with option 8 puts letters in
  alphabetical order, case only breaking ties, and its numeric sort (2)
  sorts a list with an item that is no number (it left it as it was),
  putting that item last. Regular expressions (``GrepString``,
  ``SplitString``) take Igor's POSIX classes, such as ``[[:digit:]]`` and
  ``[[:alpha:]]``, which matched the wrong characters, ``\Q…\E`` and named
  groups; ``SplitString/E=(expr)`` takes a string expression; ``date()``
  writes the day without a leading zero, as Igor (Sat, Dec 5, 2026).
  ``WaveStats`` and ``ImageStats`` give where ``V_min`` and ``V_max`` are
  (``V_minloc``, ``V_minRowLoc``, …), which pointed at an ``-Inf`` or
  ``Inf`` in the wave. ``FindPeak`` finds the first peak from the start of
  the search, as Igor (it gave the highest), finds minima with ``/N`` (it
  found none), puts the edges where the second derivative crosses zero and
  takes ``/I``; ``FindLevel`` and ``FindLevels`` find a crossing across
  NaNs, search backwards with ``/R=(x2,x1)`` and take ``/B``, ``/T`` and
  (``FindLevels``) ``/M``, which they ignored; without ``/Q`` a search that
  finds nothing stops with an error. The sliding average of ``Smooth/B``,
  and of ``/B`` in ``FindLevel``, ``FindLevels`` and ``FindPeak``, adds
  only the values of each window: after an ``Inf`` in the wave every
  average was NaN, and after a huge value, such as 1e20, the averages of
  the small values were wrong (0). ``Histogram`` without ``/B`` sets its
  bins from the data as ``/B=1`` (it used the destination's scaling), and
  bins set from the data count the maximum value (it was left out).
  ``Rotate`` by more points than the wave has keeps the X values of the
  values that do not wrap around (it moved the scaling by the whole
  rotation). A wave too large for the computer's memory (a slip such as
  ``Make/N=1e10``, or ``Redimension``, ``InsertPoints`` and ``Histogram``
  bins) is refused with a message (making it could stop athina), ``Smooth``
  keeps Igor's limit of 1 to 32767 (``Smooth 1e9`` froze athina) and
  ``Histogram/B=5`` with no interquartile range uses Sturges' bins (they
  were 1 wide whatever the data's scale); an infinite count gives an error
  instead of a Python traceback. ``IndexSort`` stops at an index with NaN
  or INF values (on a Mac with Apple silicon a NaN was taken as point 0,
  repeating a value). A NaN index reads NaN in waves of any number of
  dimensions (``m[p*NaN][1]`` read row 0 on a Mac with Apple silicon), and
  setting a wave at a NaN index, such as ``w[NaN] = 0``, ``w[NaN, 2] = 0``
  or an index wave with NaN, stops with an error (it changed point 0).
  An operation stops at a flag it does not take and names those it takes
  (``Make/Q`` and ``Smooth/X`` were taken silently), and at a mode it does
  not have (``Histogram/B=7`` binned as ``/B=3``; also ``Smooth/E``,
  ``FindLevel/EDGE``, ``Differentiate/METH`` and ``/EP``,
  ``Integrate/METH``, ``/DIM``, ``WaveStats/M``, ``Redimension/E``,
  ``InsertPoints/M`` and ``Concatenate/NP``). ``FindPeak`` sets ``V_flag``
  only with ``/Q``, as in Igor. The offset of ``StringFromList`` counts
  bytes, as ``strlen`` does (stepping through a list with ``µ`` or accents
  skipped letters), and a NaN index, offset or start is out of range in
  ``StringFromList``, ``WhichListItem``, ``AddListItem`` and ``strsearch``
  (they stopped with a ValueError). ``MatrixOp`` follows Igor's rules: 3D
  waves go layer by layer, so ``sum``, ``mean``, ``maxVal`` and ``minVal``
  give one value per layer (they gave one for the whole wave); ``beam`` of a
  4D wave gives every chunk (it gave chunk 0); an M×1 result, such as
  ``col(w, 1)``, is a 1D wave; ``normalize`` leaves an all-zero layer as it
  is (it gave NaN); and ``row``, ``col`` and ``layer`` refuse a number
  outside the wave (``row(w, -1)`` made a wave of no points).
* Metadata keyed by numbers, such as the pixels per label that **Domain
  segmentation** counts, keeps its number keys when the experiment is saved
  and opened again (they came back as text).

1.12.0 — 5 December 2026
-------------------------

New
~~~

* **Standalone apps on GitHub**: each tagged release's page on GitHub
  offers the app for Macs with Apple silicon, the Windows installer and the
  Linux packages, built there at no cost. GitLab builds them only when a
  pipeline is run by hand (:doc:`standalone_app`).

Fixed
~~~~~

* An open operations panel no longer shows the error "wrapped C/C++ object
  of type QScreen has been deleted" when a display is disconnected, as when
  it goes to sleep or is unplugged: the panel fits the screen it is on.
* **Quantify** gives an element alone exactly 100 at. % on every computer
  (some gave 99.99999999999999).

1.11.0 — 5 December 2026
-------------------------

New
~~~

* **Standalone app** (macOS): athina with its own Python, nothing to install
  first. It updates itself from PyPI in the background, into athina's own
  folder, and starts the new release after **Restart now**
  (:doc:`standalone_app`).
* **Standalone app for Windows and Linux**: an installer for Windows and
  packages for Debian 13 and Ubuntu 24.04 and 26.04, which update
  themselves the same way. GitLab's pipeline builds them for each release,
  and the Mac's disk image where it has a macOS runner
  (:doc:`standalone_app`).
* **Updates**: athina asks PyPI for a newer release a few seconds after it
  starts (**Preferences > Workspace** turns this off) and with **Help >
  Check for Updates…**; athina installed with pip shows the command that
  updates it.
* **Window menu**: **Minimize** (⌘M) and **Zoom** for the front window,
  **Spaces**, **Background Tasks**, **Bring All to Front**, and every open
  window by its title, the front one ticked; choose one to bring it to the
  front. The windows stay separate windows.
* **Help menu**: the online manual, **Keyboard Shortcuts** (⇧⌘H), the
  **Command Palette** (⌘K), this page, and **Report a Problem…**, which opens
  the issue page of the repository. On macOS its search field finds any menu
  entry.
* **Plot menu**: every plot in one list, in sections (Profiles, Time series,
  Spectra, Angles, Images); entries show their key and are greyed out when
  they do not apply.
* **Drawing tools** (⌘T): text, lines, arrows, rectangles, ellipses and
  polygons on an image, saved with the dataset; the scale bar and the color
  wheel move and resize like the rest. Distance and angle marks, and the
  marks of saved profiles on their image, are drawing objects too
  (:ref:`drawing`).
* **Cursor A** (⌘I), like Igor's Show Info: a cursor on the image or graph in
  front, and a line that reads it (:ref:`cursor-a`).
* **Point trace** in the line, XPS and plane profiles: a dot on the image
  shows where the graph point under the mouse lies (:ref:`point-trace`).
* **Peak fitting** of a profile: Voigt, Gaussian, Lorentzian and
  Doniach–Šunjić peaks, edge steps, Shirley, Tougaard, linear or constant
  backgrounds, doublets and shared widths; for XAS, edge steps through four
  points (:doc:`how_to_peak_fitting`).
* **XMCD sum rules** (**Plot > XMCD sum rules…**): orbital and spin moments
  from two spectra, each with its uncertainty (:doc:`how_to_sum_rules`).
* **STXM** tab: optical density and element maps (:doc:`how_to_stxm`).
* **Reference fit** (STXM tab): every pixel of an OD stack as a sum of known
  spectra, as aXis2000's stack fit; references from text files (the OD of
  1 nm, or μ/ρ with the density), ROIs or saved spectra, each with an
  energy shift; amounts kept positive, an offset if asked, a live try on an
  ROI, and maps in nm with the residual, saved in a new folder
  (:ref:`stxm-reference-fit`).
* **RGB composite**: up to three maps of one area in one image, with their
  overlap classes (:doc:`how_to_rgb_composite`).
* **Angle histogram** (Magnetism > Domains): the pixels of each angle as a
  rose plot (:ref:`angle-histogram`).
* **Preferences > Plots**: defaults for new graphs (:ref:`plot-defaults`).
* **Process ▾** in the profile windows: Peak fitting, Baseline, Background
  (XPS curves), Smooth, Normalize and Calibrate energy (energy axes) on that
  window's curve.
* PNG, JPEG and GIF files import as images; the frames of a GIF become
  layers.
* Drag datasets from the Data Browser onto a tool's list of datasets (w1
  and w2 of the sum rules, the maps of the RGB composite, **Only where**,
  the profile overview, STXM's I₀, the references of the reference fit) to
  use them there; the lists they would
  fill light up while you drag.
* **Folder sizes** in the Data Browser: a folder's **Size** is the memory of
  all it holds, original copies included, so the top folder shows the whole
  experiment; hover it to see how much is original copies and backups.
* **An empty Data Browser** says where to drop files and folders, with
  **Open Experiment…**, **Import…** and **Recent** buttons; it goes away
  with the first dataset.
* **Keys for the experiment**: ⌘N new, ⌘O open, ⌘S save and ⇧⌘I
  **Import**, from every window.
* **Moment maps** (**Maps** in the XMCD sum rules): m_orb, m_spin^eff and
  their ratio in every pixel of two energy stacks, with the sum rules of the
  window; binning, pixels with a small edge step left out, saved in a new
  folder (:ref:`moment-maps`).
* **Quantify** in Peak fitting: the atomic % of the elements from the areas
  of the fitted lines of every open or saved fit, with the Yeh–Lindau cross
  sections at each spectrum's photon energy or the Al Kα sensitivity
  factors; type your own σ or ÷ I₀, leave lines out, copy or export the
  table (:ref:`quantify`).
* **Calibrate** in Peak fitting: shift the energies so that a fitted line
  sits at its reference energy from the XPS table (or one you type), or the
  Fermi edge at 0 eV; for this spectrum, every spectrum of its dataset (its
  energy axis moves) or every open fit; Undo takes it back
  (:ref:`calibrate`). Also **Process ▾ > Calibrate energy…** in the Z and
  saved profile windows, without a fit: the line is found in the curve
  near its reference energy (:ref:`calibrate-profile`).
* **Fit maps** in Peak fitting: the window's model fitted in every pixel of
  an energy stack, in the background: maps of the area of each line, its
  share and its position, and the fit quality, saved in a new folder;
  binning, dark pixels left out, **Try 20 pixels** first
  (:ref:`fit-maps`).
* **Sets of spectra**: the saved areas of an image, or the spectra of a
  folder. A blue bar in Peak fitting, the XMCD sum rules and 1D data
  processing steps through a set (◀ ▶); **Fit all with this model**,
  **Sum rules of all** and **Apply to all** run the tool on every spectrum,
  and **Results of the set…** shows the table (:ref:`spectrum-sets`).

Changed
~~~~~~~

* **Operations > Operations** is now **Operations window (all tabs)**;
  **Spaces** and **Background Tasks** moved to the **Window** menu.
* **Utilities > References > XPS periodic table...** is now **Photoemission
  database...**, first in the **Utilities** menu; its window has that name
  too.
* **Edit > Undo** and **Redo** (⌘Z, ⇧⌘Z) act on the window in front — the
  typing, the drawing, Peak fitting, the sum rules, the view of an image or
  graph, or the Data Browser's last move — and say what they would undo.
* **Measure** on graphs with log axes reads and marks values, and they stay
  when the axes switch between log and linear. **Set scaling** keeps marks,
  drawings and the Measure cursors on their pixels.
* The RGB composite follows its maps when they are processed or edited.
* Cursor A's line and long names never widen a window.
* Faster: **Apply to all** of a set (50 spectra in a fraction of a second,
  was about 2 s), **Save fit** and saving the sum rules' curves refresh the Data
  Browser once; the Data Browser itself rebuilds two to three times faster
  in a large experiment; moment maps and fit maps of a stack of whole-number
  counts no longer copy it whole first.

Fixed
~~~~~

* **Keyboard shortcuts** no longer lets a command take a key a menu holds
  (⌘S, ⌘Z, ⌘K…), which then never ran the command.
* ⌘Z in Peak fitting or the sum rules undid a Data Browser move that was
  waiting to be undone, instead of their own last step.
* After **New** or **Open**, Undo no longer offers a move made in the
  experiment before.
* On macOS, a notebook, recent experiment or window whose name starts with
  Settings, Setup, Options, About, Quit or Exit stays in its menu. It went to
  the application menu in place of Settings, About or Quit, and could then
  hide that entry. Notebook names with "&" show it.
* **Atomic %**: two lines of one name in a fit (two chemical states) are two
  rows; unticking one, or typing its σ, no longer does it to both.
* **Results of the set…** in Peak fitting shows both of two lines of one
  name ("C 1s" and "C 1s (2)"); one of them was missing.
* **Fit maps** of a stack whose signal is negative everywhere fitted no
  pixel; they now fit every pixel with data, and **Try 20 pixels** says when
  there is none.
* **Fit maps** after a calibration of a whole dataset was taken back: the
  other Peak fitting windows of the dataset (each keeps its shift until its
  own Undo) put the stack's energies off by the shift. Each window now maps
  the stack on its own energies, whatever the order of the Undos.
* **Edit > Undo** in a Z or saved profile window whose energy calibration
  was taken back goes on through the views, as ⌘Z does; it was greyed out.
* **Moment maps** of a w2 on other energies than w1: a pixel without data in
  a layer of w2 that the sums do not use (a border left by drift
  correction) is no longer left empty.
* While **Fit all** or **Sum rules of all** runs, a change in the Data
  Browser no longer switches the spectrum shown in the middle of the run.
* **Moment maps** stop when another experiment opens, and are not saved when
  w1 or w2 was removed meanwhile, as fit maps.
* Opening **Spaces** no longer reopens the Python console, or another window
  you closed: Spaces shows again only the windows its view hid.
* Minimizing a line, plane or Z profile window (⌘M or the yellow button) no
  longer removes its line or area from the image; they stayed gone when the
  window came back.
* Closing the line, plane or XPS profile of a line no longer removes the
  line while another of them is still open on it.
* Closing an XPS profile whose image was closed no longer clears the XPS
  markers of the image in front.
* **1:1** and **Tight** in an image window (and the XMCD window) no longer
  go back to the whole image: with 1:1 a zoomed view stays where it is, with
  square pixels (and stays there when 1:1 is turned off); Tight fits the
  window to the area zoomed to, or to the whole image when not zoomed. A
  view of the whole image now follows an image that changes its size in its
  window (Rotate axes, Remove chunks…).

1.10.0 — 1 December 2026
------------------------

* **Color wheel** for angle maps (**Add…** under Scale bar): the colormap
  folded around a circle, each direction in the color of that angle, saved
  with the dataset and copied with the image.
* **1:1** and **Tight** keep typed H levels while the same pixels stay in
  view.

1.9.1 — 1 December 2026
-----------------------

* The program is "athina", all lowercase, in text, titles and the manual;
  new files say "athina experiment" (older files still open).
* On Linux, settings, autosaves and logs carry over from the old pyAthina
  names.
* Skipped cloud loads show as cancelled tasks, and the rotation window's
  **Layer** field follows the data.

1.9.0 — 1 December 2026
-----------------------

* The package, the command and the PyPI project are named **pyathina**.
* Fixes: the Rotate window closes with its dataset and follows replaced data;
  **Load matching** searches subfolders in the background; **Open Recent**
  keeps files it could not open yet.

1.8.2 and 1.8.1 — 1 December 2026
---------------------------------

* The Import list shows the files athina cannot import greyed out, so folders
  never look empty.
* Cloud drives: the Import list never reads files; online-only files download
  in the background before they load, and **Open Experiment** shows its
  progress.
