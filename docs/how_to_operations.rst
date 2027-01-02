Operations panel and UI reference
=================================

This page is a compact reference for the main desktop controls. Buttons that
toggle a mode use color to show their state: red usually means inactive or
ready to enable, green means active, and yellow marks the currently selected
drawing tool.

Data Browser
------------

``Import`` window
   Opened with **Import** in the Data Browser or **File > Import > Import
   Window…** (⇧⌘I).
   Browse files and folders before importing. The root field chooses the file
   browser root; ``Back``, ``Forward``, and ``Up`` navigate the file tree.
   Hover over the tab or controls for import details.

``Data Browser`` tab
   Shows the experiment tree. Single-click selects datasets, fast double-click
   displays a dataset, and slow double-click renames a dataset or folder.

Sorting
   Click a column title (Name, Shape, Size, Type, Created, Modified) to sort
   by it; click again to flip the order. Right-click the column titles for
   every sort order (also acquisition time, frame count and insertion order,
   plus **Descending**) and to choose the visible columns.

``Preview``
   Shows a small preview of the selected image, stack, or 1D profile.

``Inspector``
   Shows dataset dimensions, coordinates, metadata, and provenance as a
   searchable table.

``History``
   Shows the operation history recorded for derived datasets.

``New data folder``
   Creates a folder under the current experiment location.

``Set current folder``
   Makes the selected folder the insertion point for newly loaded data.

``Rename``
   Renames the selected dataset or folder.

``Display``
   Opens everything selected: each image or stack in a window of its own, 1D
   datasets together in one graph, as ``Display w1, w2`` in Igor. The first one
   clicked is the graph's own curve (w1), the others are added to it as with
   **Append to graph**.

``Make stack``
   Combines compatible selected images into a stack. It keeps the unit of
   their values when all of them have the same one. Unlike ones (degrees with
   radians, the axes of an XMLD angle map with other angles, an unwrapped phase
   with angles that wrap) leave it without,
   and the status bar says so. Its layers keep their z values, their energies
   say, when all the z axes have one name and one unit; otherwise they are only
   numbered, and the status bar says that too.

``Combine into 4D…`` (right-click)
   Joins selected stacks of one size into a 4D dataset, one chunk each
   (:doc:`basics/four_d`).

``RGB composite…`` (right-click)
   Shows one to three selected maps in one image, or their eight overlap
   classes (:doc:`how_to_rgb_composite`).

``Slice viewer`` (right-click)
   Shows each selected stack along its rows, columns and layers
   (:doc:`basics/slice_viewer`).

``Show metadata``
   Opens a searchable metadata table and the dataset note.

.. _change-scaling:

``Change Scaling…``
   Sets start, step, end, units and label of the axes, of one dataset or of
   several at once. It opens

   * with **Data > Change Scaling…**: no dataset is chosen yet;
   * with a right-click on datasets in the Data Browser: those selected are
     chosen;
   * with a right-click on an image, in the Slice viewer, on a saved profile or
     on a graph with several curves: the datasets of that graph are chosen, and
     the list shows only them (**Only those of the graph in front**).

   Choose the datasets in the list on the right, several with ⌘ (Ctrl on
   Windows and Linux) or ⇧. Tick the axes that you want to change: X, Y, Z
   (layers) and T (chunks). Under **Type** choose which two of start, step and
   end you type; the third is grey and calculated for each dataset from its
   number of points. So with **Start and step** images of other sizes get
   the same pixel size and each its own end, and with **Start and end** each
   its own step.

   The fields show what the datasets have now. Where they differ, the field is
   empty and says **different**: as long as you type nothing there, each dataset
   keeps its own value. What you typed stays when you choose other datasets.
   An axis without a typed start, step or end keeps its points, so uneven
   energies stay as they are when you type only a unit or a label. **Set units
   of the values** is for the unit of the data themselves, such as ``counts``.

   Below is the command of Igor that does the same (``SetScale``). Igor has no
   command for labels, nor for the unit alone of uneven points: **Do It** sets
   them, and a line after ``//`` says so. **To Console** and **Copy** take only
   the command. When one of the datasets cannot be changed now (its drift
   correction still runs, say), none is changed, and the window says why.
   Backups are left out. Each dataset has the step in its own history. There is no
   Undo for all of them together: **Restore** takes an image back to its own
   backup, when it has one.

   Drawings, marks,
   the area and the line on the image, the areas of saved profiles and the
   Measure cursors stay on their pixels, and a zoomed view on its part of the
   image; a calibrated mark or Measure keeps the value it reads. What a saved
   profile of the :doc:`Slice viewer <basics/slice_viewer>` says of its place
   follows the energies of the layers too. Where uneven steps
   become even ones, a slanted line, a polygon or an ellipse does not fit its
   pixels any more: the mark of such a saved profile goes off the image, the
   status bar says so, and it is back after **Restore**.

``Remove``
   Removes the selected item from the in-memory experiment.

Image display windows
---------------------

``Auto``, ``µ±3σ``, ``Lock`` and the level fields appear under the toolbar while
``Hist`` is on.

``Auto``
   Recalculates contrast from the visible image area, or from a marquee drawn
   while ``Hist`` is on. An ROI is not used for contrast.

``µ±3σ``
   Sets contrast to mean plus or minus three standard deviations of the same
   area as ``Auto``.

``Hist``
   Shows or hides the histogram panel and precise ``H_low``/``H_high`` fields.

``Lock``
   Appears with the histogram controls. When checked, contrast levels stay
   fixed while layers or calculations update.

``H_low`` and ``H_high``
   Edit the histogram low and high display levels numerically. Moving the
   histogram handles updates these fields, and editing the fields moves the
   handles. Type them in either order: a low level above the present high one
   (100 of 100 to 200 on an image shown from 0 to 50) stays in its field and
   counts once the high level is typed.

``Copy``
   Copies the rendered display, including axes and visible annotations, to the
   clipboard.

``1:1`` (``1:1`` in a square)
   Locks the X and Y axis scales to equal screen spacing.

``Tight`` (``t`` in a filled square)
   Fits the image (zoomed in, the area shown) tightly inside the graph area
   to reduce margins.

``Show saved profiles``
   Opens an overview of the image's saved line, z, plane and XPS profiles,
   each drawn on the image in its own color. Profiles of one kind with
   different x axes (pixels and µm, kinetic and binding energies) or different
   values (sums and means) get a graph for each, on tabs of their own. On the image itself, **On image** in a
   saved profile's window shows or hides its mark, which stays as it is when
   the dataset is shown again (:ref:`drawing`).

Profilers
---------

``ROI Draw``
   Select ``Line``, ``Rectangle``, ``Circle``, ``Ellipse``, or ``Polygon``.
   The selected button turns yellow. ``Clear`` removes the active drawing
   selection immediately.

``Set Rectangular ROI`` / profile ROI check box
   Shows or hides the rectangular ROI used by many operations (not by
   contrast).

``Set line ROI`` / line ROI check box
   Shows or hides the line ROI used by line, plane, and XPS profiles.

``Mean value`` / ``Summed ROI intensity``
   Chooses the statistic used by z-profiles.

``Plot z-profile``
   Enables rectangle drawing by default when no ROI is present, then extracts a
   layer-by-layer signal through the selected ROI.

``Plot line profile``
   Enables line drawing when no line exists, then extracts signal along the
   line. ``Width`` in the profile window controls sampling width.

``Plot plane profile``
   Enables line drawing when no line exists, then extracts a distance-vs-layer
   image slice through a stack.

``Plot XPS profile``
   Opens the XPS profiler. Calibrate the dispersive axis with Low KE, High KE,
   STV, EPP, photon energy, and work-function controls before sampling.

``XPS profiles from saved settings``
   Right-click images in the Data Browser (or press ⌘K, "XPS profiles"): each
   selected image gets an XPS profile ``<name>_xps`` with the line, width
   and XPS scale saved by **Presets > Save current parameters** in an XPS
   profile window, as Igor athina's "Extract XPS profile from saved
   settings". Start voltage, photon energy, energy per pixel and work
   function come from each image's metadata when it has them, from the
   saved settings otherwise; the energy per pixel and the width are converted
   for an image with pixels of another size. Stacks, and images the saved line
   does not fit, are skipped with a note.

Profile graph windows
---------------------

``Save``
   Saves the current profile curve and its acquisition geometry.

``Presets``
   Saves the profiler settings, or restores them on the active image. XPS
   profile settings are kept with the experiment.

``Width``
   Sets the sampling width for line, plane, and XPS profiles: this many lines,
   1 px apart, are averaged. This is a data sampling width, not a plotted-line
   style. Igor athina's line profile Sampling w and iXPS Width w are Width
   2w + 1 here (:doc:`profilers`).

``Reverse``
   Reverses ordinary spatial line profiles. XPS profiles keep their calibrated
   Low-KE to High-KE energy scale instead.

``Measure``
   Toggles graph measurement cursors and measurement controls.

``Style``
   Opens plotting appearance controls such as color, line width, line style,
   markers, fill, grid, and legend visibility.

``Curves``
   Selects which curve in a multi-curve graph receives style changes.

``Compare``
   Allows another compatible 1D dataset to be overlaid for comparison.

1D data processing
------------------

Opened with **Window > Panels > 1D Data Processing** (its commands are also in **Analysis > Spectra**); it acts on the active line,
Z, XPS or saved profile (its **Target** line). **Process ▾** in a profile
window opens Peak fitting, Baseline, Background (XPS curves) or Calibrate
energy (energy axes, :ref:`calibrate-profile`) on that window's curve
directly, and this panel on it for **Smooth…**, **Normalize…** and the
rest.

``Expression``, ``Mean = 1``, ``Mean = 0``, ``Region mean``, ``Region max``
   Arithmetic and normalisation of the curve; **Apply** saves the result.
   ``Region max`` divides by the highest point, noise included: for noisy
   spectra, or to compare spectra of different counts, use ``Region mean``
   over the top. In an expression a power is written ``^`` or ``**``, and a power of a
   power needs brackets, as in the image formulas. Another curve (``w2``) is
   interpolated at the points of ``w1``, a curve of angles the short way: halfway
   from 179° to −179° is 180°. The expression itself takes angles as numbers.

``Smooth``
   The chosen smoothing algorithm with its parameters. Of a profile of angles or
   of a phase the means are circular, as in **Binning**; median, minimum, maximum,
   percentile and Hampel order the angles as plain numbers.

``Baseline...`` and ``Background...``
   Baseline controls, and linear, Shirley or Tougaard background subtraction.
   With **Edge average** N, the background hangs on the means of the first and the
   last N points. Linear is the straight line through the two, each at the mean
   energy of its points, so it removes a straight slope for any N; Shirley and
   Tougaard take them for the first and the last energy: on a steep slope take few.
   An energy measured more than once counts as one point, the mean of its readings.
   When a fit on the **Auto** tab has too few points or does not find a curve, or when no
   scale B brings a Tougaard background to the other end, the window says so and
   there is nothing to save. Without **Pre-smooth**, a hull goes below (above, with
   negative peaks) every reading of an energy measured twice.
   They keep the curve they were opened on; a line under its name says when
   the dataset was changed since.

``Peak fitting...``
   Fits the curve with peaks, doublets, edge steps and a background
   (:doc:`how_to_peak_fitting`).

``Set`` (the blue bar at the top)
   A set of spectra (:ref:`spectrum-sets`): ◀ and ▶ bring each spectrum's
   window to the front, as the target. Make an operation on one spectrum
   (``Mean = 1``, ``Mean = 0``, ``Region mean`` or ``Region max``, the
   marquee's Pull to zero, ``Smooth``, or an expression of w1 alone), then
   **Apply to all** makes it on every spectrum of the set, with the same
   region and parameters (a region in eV is turned into the unit of a spectrum
   in meV or keV); the results go to a new folder ("Au4f norm_max"),
   which is a set of its own for Peak fitting. A spectrum it cannot be made
   on (the region outside its energies or in another quantity, a zero
   reference) is named.

Drift correction
----------------

All four automatic methods measure the drift on the structure of the sample.
What stands still on the camera, the uneven light, the gain of its pixels,
spots of dirt or the rim of a round field of view, would pull the match towards
no shift; in a raw image of a few per cent contrast it is stronger than the
sample. So each region is smoothed over 1 to 5 pixels and freed of its
background, as far as noise and sample need it. This serves the measurement
only: the layers themselves are moved as they are. Single hot or dead pixels, rows and
columns of the camera and cosmic rays are left out of it. A region with a side below
48 pixels is compared by its values as they are.

athina estimates how certain each shift is. A layer that does not match the
reference (its contrast changed with the energy, say) is measured on the nearest
layer that does. Where the shifts are not all known to a tenth of a pixel, as in
small or noisy images, every layer is also measured on the two before it, and on
the reference with **Cumulative**. A layer whose shift does not fit these
others is moved to where they agree; where they do not agree, it is named as
uncertain. This can take several times as long. It is not done in regions with a side
below 48 pixels, nor where layers may turn, scale or skew.
When the correction ends, athina names the layers

* that could not be measured: noise, no contrast, nothing but the light and
  the pattern of the camera's pixels, or only straight edges or stripes, which
  look the same after a shift along them. They are left where they are, or moved
  like their neighbour with **Cumulative**;
* whose shift is uncertain: it may be wrong by a pixel or more, and may be right
  all the same. Look at them before you use them.

Smaller errors are not told. In small images (128 pixels) with few particles, or
with nothing but wide and smooth structure, half a pixel to one is common.

A structure on the detector that is as strong as the sample and as wide, such as
scratches, the honeycomb of an image intensifier or fringes of the light, gives a
second match at no shift. athina tells the two apart where enough of the image shows
both. Where it cannot, the shift can be some pixels wrong, and that is not always
noticed: divide such images by a flat field first (**Normalise By Image**), or draw an ROI on a
feature of the sample that is clear of it, and look at the result.

``Whole pixels (automatic and manual)``
   Above both groups. Moves layers by whole pixels, as Igor athina's drift
   correction without sub-pixel shifts: the shifts found are rounded to the
   nearest pixel and the values are copied, never interpolated, so every
   layer keeps its noise and sharpness. Unticked (the default), layers move
   by the shifts found, interpolated (linearly for manual drift,
   **Registration** and **Feature**, as **Preferences > Interpolation** sets
   for **Correlation** and **Phase**): a half-pixel shift averages
   neighbouring pixels, which smooths that layer's noise. A map of angles
   (units degrees or radians) with neighbouring pixels on both sides of the
   wrap, such as 179° and −179°, takes the nearest pixel's angle instead, as
   in **Rotate image…**: interpolated angles are wrong there. So does a map of
   numbers, of particles or domains: between 0 and 2 lies the number of
   another one.
   It applies to automatic and manual corrections and to **Apply saved**,
   which then refuses corrections that turn, scale or skew a layer;
   rotation, scale and skew are off while it is ticked. It took the place
   of manual drift's **Subpixel correction**.

``Registration``
   Uses image-registration alignment on the active stack. Optional rotation,
   scale, and skew controls make the transform more flexible; without them it
   moves a layer by the shift alone, measured in the whole image or your ROI.
   A layer that it,
   or **Feature**, cannot fit is only shifted, by phase correlation, and named
   when the correction ends.

``Feature``
   Finds corners and spots that look alike in two layers, and takes the transform
   that most of them agree on; the structure of the sample there gives it to a part
   of a pixel. Where too few agree, or they match at a place where the images do
   not, the layer is shifted by phase correlation, and named.

``Correlation``
   Uses normalized cross-correlation in real space: at every shift the two
   regions are compared only where they overlap. Pixels
   without a value (NaN), such as the corners a rotation leaves empty, are
   left out. Shifts at which less than 30 % of the region overlaps are not
   considered. A layer whose contrast is clearly inverted is found as well.
   Magnetic domains that show at an absorption edge and not in the reference
   layer draw the shift along their contrast. Where a layer shows them, its
   shift is measured on the small structures (particles, scratches) that both
   layers share. Domains as small as these can still draw it by some tenths
   of a pixel. Stripe domains that the other helicity inverts match as well
   half a period away: draw an ROI on a particle there.
   This is the default for new experiments.

``Phase``
   Finds the place of the match by phase correlation, which evens out the
   spectrum partly, and measures the shift there as **Correlation** does, on
   the structure of the sample. The two differ where a sample matches at more
   than one place. A layer whose contrast is inverted is found as well.

``Reference frame``
   Chooses the layer used as the drift reference. It follows the displayed
   layer until the user changes it manually; that layer then stays, also after
   a run or **Restore**, until another image is the target.

``Phase upsample``
   Controls sub-pixel precision for phase-correlation alignment.

``Worker threads``
   Sets the number of worker threads used by automatic correction.

``Auto ROI count``
   Sets how many automatically selected ROIs are used by auto drift.

``Use ROI``
   Restricts drift estimation to the active rectangular ROI. On images with a
   round field of view it can reach over the field's edge: the dark
   surroundings are left out, as long as the field itself shows enough.
   Drift stops and says so when the box is ticked and the image shows no
   rectangle (a line drawn since takes it away).

``Cumulative``
   Estimates drift frame-to-frame and composes transforms back to the
   reference. This can help when contrast changes gradually through a stack.
   A layer that cannot be measured (blank, say) is passed over: the next one
   is compared with the last layer that was measured. So is, where layers may turn,
   scale or skew, one that could only be shifted. Where that last layer does not match
   either (the contrast changed for good), the layers from there on are aligned
   to each other only, and named as uncertain.
   The small errors of all steps add up: a long series whose layers look alike
   is corrected more exactly without it. A step that does not agree with
   the shift measured on the reference and on the layer two before is
   corrected, as described above.

``Allow rotation``, ``Allow scale``, ``Allow skew``
   Enables extra transform degrees of freedom for image registration. What is
   unticked stays out, except that **Allow skew** fits a whole affine
   transform, in which the layers can be turned and scaled too.

``Save drift metadata``
   Stores correction matrices and settings in the dataset metadata. A
   dataset corrected more than once, automatically, by hand or with **Apply saved**, keeps all
   its corrections together, so that **Apply saved** moves another stack as
   they moved this one. A correction made while it is unticked removes
   them: they would no longer be what the dataset got. Later corrections are then not
   saved either, until **Restore** brings the images of before back.
   The same holds after an operation that gives the images other rows, columns or layers: a
   dataset that was corrected, then cropped, binned, turned or appended to, and corrected again,
   has no saved corrections. athina says so when the correction ends. To move a partner stack alike,
   use **Apply saved** before you crop, and correct it once more by itself.
   4D data keep the corrections of one chunk, the last one that **Drift** or
   **Auto drift** corrected, and of what moved that chunk after it, by hand or with
   **Apply saved**. When that chunk was moved before by others (it took those
   of another chunk with **Apply saved**, say), none are saved, and the
   status bar says so: they would be only a part of what moved it.

``Drift``
   Runs drift correction with the selected method and settings. When a layer
   would move by more than a tenth of the image (and more than 8 pixels),
   which drift hardly ever does, athina asks before applying the correction (**Cancel** leaves the
   stack as it was; keys do nothing in the question for its first moment, as
   it can come while you type somewhere else): images that differ too much to compare, such as XMLD
   images at other light angles, give a false correlation peak. Draw a region
   on a feature all layers share, or try another method.
   Where a layer moves away from the edge of the image, its edge pixels are
   repeated, here and in every correction below: that border shows no sample.
   Crop it (**Partition wave**) before you measure or fit there.
   Every layer moves by a number of pixels. On an axis with uneven steps that is not one length, so
   a part of the image is still off its place afterwards, and athina says so. Resample the images to
   another number of columns or rows first (the steps are even then), and correct those.

``Auto drift``
   Selects ROIs automatically, those that give the drift most exactly in a few
   of the layers and are spread over the image, combines their shifts, and applies the
   correction to the whole stack. They are a quarter of the image wide (64 to 512 pixels),
   and larger where the sample's structure needs it. A layer in which they do not agree
   is measured in the whole image. It only shifts the layers, by
   **Correlation** or **Phase**; with another method chosen it uses
   **Correlation**, and the status bar says so. The edge of a round field of view stands
   still while the sample drifts under it: ROIs inside the field are taken
   where they agree on a larger drift than those on its edge.

``Apply saved``
   Applies the drift corrections stored with the dataset selected in the Data
   Browser to the stack in front, a partner that drifted alike. The dataset
   they were made on has them already, and is left as it is; of 4D data the
   chunk they were made on, while its other chunks can take them.
   They are all the corrections that chunk got: a chunk that took the first
   of two already gets it once more (the status bar says so), so apply them
   when the chunk is corrected to the end.
   Layers are paired by their number (layer 0 takes the correction of layer
   0), not by their energy; the status bar says so when the two stacks were
   scanned in opposite directions. Where x or y runs the other way in one of the two, they are
   taken for mirror images: the shifts along that axis are turned round, and the status bar says so.
   When you gave only one of them another scaling (**Change Scaling…**), give the other one the same first.
   Layers that they only move are moved by their shift, interpolated as
   **Preferences > Interpolation** sets (as **Correlation** and **Phase**
   moved them); layers that they turn, scale or skew, linearly.
   Where each pixel takes the nearest one (a map of angles or numbers, or **Nearest** in
   **Preferences > Interpolation**), layers can only move by whole pixels. Both are saved then:
   the shifts that were measured, and the whole pixels moved. A stack that is interpolated is
   moved by the first, one that takes the nearest pixels by the second, as the one before it was.

Manual drift correction
-----------------------

``Manual drift``
   Enables manual correction mode and shows the cursor used to align layers,
   in the middle of what the window shows (zoom in first to place it
   precisely). An Interactive XMCD window has its own drift instead: there
   the arrow keys move w2 by **Drift px**.

``Anchor``
   Stores the current cursor position as the reference point.

``Drift image``
   Shifts the current layer so the current cursor position matches the anchor.

``Cascade``
   Shifts the current layer and every layer after it, all by the shift that
   brings the cursor onto the anchor in the current one.

``Click + advance``
   Click a feature to drift the current layer to the anchor, then automatically
   advance one layer.

``Linear drift``
   For a feature that drifts evenly: place the cursor on it and press the
   button in a first layer, then again in a last one. The layers between are
   shifted in proportion to their number, so that it stays where it was in the
   first; the other layers stay as they are. When layers are removed, inserted
   or turned round in between, the start stays on its layer; if that one is
   removed, set the start again.

``Save ref`` and ``Show ref``
   Save and display a reusable global reference marker. It stays on its pixel of the image it was
   saved from, as the anchor does, when that image gets another scaling.

``Whole stack`` / ``Current image``
   Selects whether global-reference drift applies to the full stack or only the
   displayed layer.

``Drift to ref``
   Aligns to the saved global reference.

``Restore``
   Restores a dataset from its automatic ``_undo`` backup when available.

Processing operations
---------------------

``Insert``
   Inserts selected images before the current layer of a stack. They need
   the stack's size in pixels and its axis units; their axes may start
   elsewhere (a scan at another position): the layers take the stack's axes,
   as a stack made from selected images takes those of its first image. An
   image whose z axis has another name or unit than the stack's leaves all
   layers numbered 0, 1, 2, …: athina asks first when the stack's own z
   values (its energies, say) would be lost. Layers that are only numbered
   (0, 1, 2, …) stay numbered so with the new ones. Marks stay on their image.

``Append``
   Appends selected images to the end of a stack, as Insert does.

``Extract range``
   Creates a new stack from a chosen layer range.

``Remove``
   Removes selected layers from a stack.

``Unpack to source``
   Writes each layer of a stack back into the image it came from, after
   drift correction for instance. The source needs the stack's size in
   pixels and keeps its own x and y axes, as in Igor athina. It overwrites
   the sources without a backup (it asks first, naming them with their
   folders). A stack imported from an experiment together with its images
   writes into those imported. Complex stacks unpack as
   well; a real source given complex layers becomes complex, as in Igor
   athina (the question says which). A layer that came from a backup is not
   written back: the backup is protected. athina also refuses when it cannot tell which
   image each layer is: for 4D data and all that was made of it, and after a
   console command that can have moved layers. Nor does it write into a
   source whose layers or chunks may have been moved since (Insert, Remove,
   Flip stack, Remove chunks, some console commands): their numbers mean other
   images then. Images added behind its layers with Append do no harm. A source that
   images were inserted into before the stack was made gets all its layers
   back, those inserted as well; the datasets these came from stay as they are.

``Restore``
   Restores the selected processed dataset from its backup. What was drawn on
   the image since the backup stays, unless the pixels moved in between (a
   rotation, a crop, binning): then the drawing of the backup's time comes
   back, in a second window that draws apart too.
   After Change Scaling, what is drawn, the saved profiles, the area, the
   line and Measure stay on their pixels, on the backup's axes again. After Remove
   chunks or Swap z ↔ t, the chunk and layer shown before them are shown.

``Average stack``
   Averages all layers into one image. Maps of angles take circular means,
   as in **Binning**. Layers without any value are left out, and the status
   bar names them; so do ``Average`` of the console and of a macro.
   A pixel without a value in one of the other layers has none in the average.

``Flip stack``
   Reverses layer order. In 4D data that of every chunk, as the chunks share
   their axes.

``Rotate axes``
   Permutes the X, Y, and Z axes while preserving coordinate metadata. In 4D
   data those of every chunk. A Z that turns back (a field run up and down
   again, energies in no order) cannot be the axis of an image: the new X or Y
   counts the layers then, the status bar says so, and a backup keeps the
   values. Rotated back in the next step, the layers have them again. In the
   console and in scripts, which make no backup, the metadata keeps them
   (``z_before_rotate_axes``).

``Binning``
   Reduces image size by averaging neighboring pixels or layers. A map of
   angles (units degrees or radians) takes the circular mean of each bin,
   not the mean of the numbers: each angle becomes a unit vector, the
   vectors are added, and the bin gets the sum's direction, so 179° and
   −179° average to 180°. The period is 180° for an XMLD angle map (axes:
   +89° and −89° average to 90°) and a whole turn for other angles
   (directions). A bin whose angles cancel exactly has no mean: NaN. The
   dialog says when this applies. In a map of numbers, of domains or
   particles, the mean of two numbers is that of another domain: bin the
   image, then make its map. The status bar says so. An energy per pixel in
   the metadata (``EPP``)
   goes with the pixels, here and in **Resampling**: twice as much after 2 × 2.
   With other factors for x than for y it becomes ``EPP x`` and ``EPP y``, and
   ``Pixel width to height`` is added to the metadata: an XPS profile askew to
   the detector's axes needs it.
   Pixels and layers that fill no whole bin are left out: those at the highest
   x, y and z (of binding energies at the lowest), also of a dataset stored
   from high to low, so that two datasets still lie on each other. Layers that
   only have numbers go from the last one.

``Resampling``
   Resizes data to a requested shape using interpolation. It takes single
   points, also for a smaller image: the noise of a pixel stays, and what lies
   between the points is left out. **Binning** averages all pixels and lowers the
   noise. A map of angles
   takes the nearest pixel's value whatever interpolation is chosen (the
   dialog shows it): interpolated angles are wrong across the wrap. So does a
   map of numbers, of particles (**Particle analysis**), domains
   (**Segment**), clusters (**Spectral PCA**) or overlap classes (**RGB
   composite**), and a stack made of such maps.

``Normalise by image``
   Divides an image or stack by a selected image reference, which stays
   selected in the Data Browser for the next image.

   Where the image is almost 0 or negative, as beside a round field of view once a
   dark image was subtracted, the result is noise and can be huge. The status bar
   says so when the image has negative pixels. Tick **By image: no dark pixels** under these
   buttons of the panel: the result is empty (NaN) where the image you divide by is below
   5 % of its median, that of the pixels with light. The status bar says how many
   pixels that are. The tick counts for the command in the menu, too, until you take
   it off or close athina. (:ref:`leave-out-dark-pixels`)

``Normalise by line``
   Divides each layer by one number: the first layer by the first value of a
   selected 1D reference, and so on. The reference needs as many values as
   the stack has layers, and stays selected too. When both give energies (meV,
   eV and keV are converted), these must agree: a curve scanned in the opposite
   direction is turned round first, one at other energies is refused, also
   for a single image. A
   reference over anything else (times, a line in µm) goes by number; it is
   turned round too where it was scanned the other way (a field, a voltage).
   One without a unit goes by number, and so does a Z profile of the stack
   itself, though the energies of one of the two were put right since.

``Normalise by stack``
   Divides the active stack by the stack selected in the Data Browser, as a
   new dataset ``<name>_norm_stack`` (Igor athina's "Stack with stack"). The
   reference stays selected for the next stack. A
   prompt asks which reference layers to use: leave it empty to divide layer
   by layer (both stacks need the same number of layers), enter ``N`` to
   divide every layer by reference layer N, or ``N1-N2`` to divide by the
   average of layers N1 to N2 (layers count from 0), taken as **Average
   stack** does. Pixels where the
   divisor is zero become NaN.
   The result of all three is a ratio: it has no unit, whatever that of the
   source. The values are not converted: when two images or stacks are in different
   units (nA and pA), the status bar says so.

   Layer by layer, two scans in opposite directions (energies from 700 to
   720 eV, and from 720 to 700 eV) are paired by energy: the second is
   turned round. An energy measured twice, or read back a little lower or
   higher than the one before, makes no difference, and layers at one energy
   (plus and minus helicity, say) keep their order; a loop (up and down again)
   is paired by number, and so are a few images all taken at one energy, field
   or temperature. Of two stacks over kinetic and binding energy, which run
   against each other in one scan, none is turned round.
   Two scans at other energies are put together by number, too, and the status
   bar names the first layer where the energies differ by more than half a step.
   It also says when the pixels of the two have other sizes.
   Layers that only have numbers are paired by number; use
   **Flip stack** on one of the two if they were taken the other way round.
   **XMC(L)D**, **Calculate**, **Calculate OD** and **Combine into 4D** pair
   the layers of two stacks in the same way.

``Centre histogram``
   Subtracts from each layer the centre of a Gaussian fitted to its
   histogram (256 bins from the minimum to the maximum; a stray pixel, such
   as a saturated one, that would make the bins wider than the noise is left
   out; where all pixels but a few strays have one value, it is that), as Igor athina's "Center image histogram".
   That puts the most frequent value at zero. It is
   zero XMCD or XMLD only when non-magnetic ground fills most of the image, or
   when both kinds of domains cover equal areas and noise merges their peaks. With
   unequal domains the larger one becomes zero, and the other gets twice its
   value; the status bar says when the histogram has two peaks (it cannot tell when
   noise merges them). For the true
   zero use **Zero in ROI** in **Interactive XMC(L)D** on a place without signal.
   The dataset changes; ``Restore`` undoes it. The History lists the shift
   of each layer. When a fit fails, that layer uses its fullest histogram
   bin and the status bar says so.

``Calculate``
   Calculates a new dataset from two selected datasets using an expression such
   as ``w1 + 2*log(w2)``. ``log`` is the logarithm of base 10 and ``ln``
   the natural one, as in Igor. A power is written ``^`` or ``**``. A power of a
   power needs brackets, ``(w1^2)^3`` or ``w1^(2^3)``: Igor reads ``w1^2^3``
   as the first and Python as the second, so athina takes neither.
   ``where(w2 > 0.1, w1, nan)`` leaves out the pixels where ``w2`` is small.
   Such a mask has the values of ``w1`` and keeps their unit: a masked map of
   angles is still one. Other results have no unit.

``Interactive``
   Opens the interactive two-image calculation window.

``Background``
   Subtracts a fitted background from the active image or stack. **Polynomial
   surface** fits one surface of the given order in x and y, over the values of
   the axes, so that uneven steps bend no slope. The other three
   fit a polynomial of that order to every line of pixels by itself and
   subtract it from that line: every row (**Mean profile along X**), every
   column (**Mean profile along Y**), or every line of pixels parallel to one
   you draw (**Profile sampled from drawn line**). That takes away stripes and
   slopes which change from line to line, and with them the mean of each
   line, so rows (columns, lines) that differ in brightness come out alike;
   to keep such differences take the surface. **Use rectangular ROI** fits the
   pixels in the rectangle only; the background is taken off the whole image
   all the same. A line drawn at a slant crosses the corners of the rectangle
   with a few pixels only. They set the level of their own line, but the shape
   of the background there and beyond comes from the longer lines. If you turn, crop or
   rescale the image before you draw the line athina is waiting for, no background is removed.

   A dark surround, as of a round field of view, bends the background: inside the
   field a false slope stays, which can be larger than the domains. The status bar
   says when the dark border is large. Draw the rectangle inside the field, or set the
   surround to NaN first: **Calculate…** with ``where(w1 > 50, w1, nan)`` and a level that
   suits your image. (w2 is any dataset of the same size, a copy for example.) Pixels
   without a value take no part in the fit.

``Flatten``
   Corrects smooth background variation to flatten the image, as Igor
   athina's Flatten: the background of each layer is the layer smoothed by
   an n×n filter (**Array size**, odd) applied **Number of passes** times.
   **Gaussian** is Igor's ``MatrixFilter gauss``, whose weights fall to
   0.254 of the centre at the edges of the matrix: a Gaussian whose sigma
   is 0.302 (n − 1) pixels. Beyond the edges of the image the edge pixels
   repeat. **Background** says what is done with it, as Igor athina's two
   kinds: **Subtract** (additive) takes it away; **Divide**
   (multiplicative) divides the layer by the background scaled to mean 1,
   for illumination that varies across the image, so the layer keeps its
   level. Where the background is 0 or less the result is NaN, and a
   layer whose background has a mean of 0 or less is refused.

   **Choose the array much larger than what you want to keep.** Whatever is
   larger than the array is taken away with the background, domains too, and only
   their rims stay. Details up to about a quarter of the array size keep most of
   their contrast (**Median**: single spots up to half of it). The size 15 it starts with
   keeps about 4 pixels: for domains take a quarter of the image or more. A dark
   surround of a round field of view leaves a bright rim inside the field; set it to
   NaN first, as for **Background**.

   A stack that takes long shows a progress window, here and in **Filter**, **Threshold**,
   **Edges**, **Second Derivative**, **Binning** and **Resampling**; **Cancel** leaves
   the stack as it was.

``Filter``
   Applies spatial filters such as smoothing or denoising, with an n×n
   matrix (odd) applied a number of passes. **Gaussian smoothing** is
   Igor's ``MatrixFilter gauss``, as in Flatten, so its width follows from
   the matrix size; **Sigma / strength** sets the width of **Bilateral**
   and **Unsharp** only. Of a map of angles **Average** and **Gaussian**
   take circular means, as **Binning**; the other filters work on the
   numbers.

``Threshold``
   Creates thresholded data or masks from intensity criteria. **Otsu** splits the
   grey levels into two classes. A few hot or dead pixels are left out of its scale:
   those far brighter or darker than any level that neighbouring pixels share. The
   status bar gives their number. They are still in the image. A hot pixel that a
   filter or a shift by part of a pixel has spread over its neighbours is not told
   from the image: take hot pixels out before (**Filter**, Median of 3).

``FFT filtering``
   Opens an interactive Fourier-domain mask editor for the image in front, or,
   from the Operations Panel or the Data Browser, the one selected. The frequencies of an axis
   whose steps are uneven go by its mean step, and the axis says so. Of a map
   of angles that wrap (179° beside −179°), such as a phase, the directions
   are filtered: their cosines and sines, whose transform the window shows.
   A phase that does not wrap in the layer shown is filtered as other values are.
   A mask belongs to its layer and its axes: after a change of the layer, the
   pixel size or the unit, draw it again.

``Edges``
   Runs edge detection on the selected image. The two thresholds of **Canny**
   count on 255 grey levels from the darkest to the brightest value; a few hot
   or dead pixels are left out of them, as for **Threshold**.

``Partition wave``
   Crops every layer to the marquee (or, without a marquee, the rectangle
   ROI) into a new image ``<name>_PART``, trimmed to an even number of rows
   and columns, as Igor athina's Partition region.

``Partition layer``
   The same for the layer shown in the image window only
   (``<name>_PART_L<layer>``).

``FFT`` (⇧F)
   The magnitude of the 2D Fourier transform of the image, or of every
   layer of a stack, as a new dataset ``<name>_fft`` that opens in its own
   window. Zero frequency is in the centre and the axes are spatial
   frequencies kx and ky in 1/(the x and y units) (in Å for a pattern in
   1/Å), so the distance of a peak from the centre is one over its period. With a marquee on the
   image, only the marked region is transformed, cropped to even sizes as
   ``Partition region`` does; the marquee stays. As Igor athina's FFT, the
   magnitude is not normalised; values that are not finite count as the
   layer's mean, and a layer without any value stays empty. An axis whose steps are uneven (energies with finer steps at
   an edge) counts with its mean step, and the status bar says so: its
   frequencies are right only after **Resampling** to another size, which
   makes the steps even. Along an axis without a mean step (images taken one
   after the other at one energy) the frequencies are per pixel. For 4D data: the chunk shown, or every chunk with
   **All chunks**.

``Rotate image…``
   Rotates the image or stack by any angle, as Igor athina's "Image
   rotation". Drag the slider (−180° to 180°, counter-clockwise) or type the
   angle; **Flip y-axis** reverses the rows first. The window previews the
   layer shown (scroll over it, or **Layer**, for others). **Save copy**
   makes ``<name>_rot`` and opens it; **Overwrite** replaces the dataset and
   keeps a backup (``Restore`` undoes it); **Reset** returns to 0°. The
   image grows to hold the rotated corners, pixels outside the source are
   NaN, and the pixel size and the image centre stay. Turned by 90°, an image
   that is then narrower than one pixel becomes one column (or row), its
   middle. A map of angles (units
   degrees or radians) takes the nearest pixel's angle instead of an
   interpolated one, and a map of numbered particles, domains or classes the
   nearest pixel's number, as ``Rotate (meta)`` does. An image whose x and y are in
   different units (a band map's deg and eV) can only be flipped or turned by
   180°: ``Rotate axes`` exchanges its axes. An energy per pixel in the
   metadata (``EPP``) is turned with the image. Where the pixels are not
   square (by more than 1 %) it is kept only when the image is turned by a
   multiple of 90°; the status bar says so, and the XPS profile of such an image
   says that none is recorded. For 4D data, Save copy
   rotates the chunk shown (or every chunk with **All chunks**); Overwrite
   rotates every chunk.

   .. figure:: _static/manual/image-rotation.png
      :alt: The Rotate image window with the angle slider and a preview.
      :width: 560px

``Set Rectangular ROI``
   Shows the ROI used for ROI-based operations.

4D data processing
------------------

Opened with **Window > Panels > 4D Data Processing**; its commands are also in **Data > 4D Data**. It acts on the 4D dataset in
the front image window (:doc:`basics/four_d`); the processing operations above
work on the chunk shown, or on every chunk with **All chunks** in the image
window, which the experiment file keeps. Every chunk is worked on in the
background, behind a progress dialog (a run shorter than 0.3 s shows none):
the windows keep showing, and none takes clicks or keys until the run has
ended. **Cancel** stops it after the chunk being worked on and leaves the
dataset as it was. A dataset changed meanwhile, by a drift correction that
ends, keeps the change: the run's result is not applied, and a message
says so.

``Extract chunk`` and ``Split to folder``
   Copy chunks into a new dataset, or every chunk into its own stack in a
   new folder.

``Remove chunks``
   Removes chunks; a backup is kept.

``Swap z ↔ t``
   Exchanges layers and chunks.

``Average chunks`` and ``Sum chunks``
   The mean or sum of all chunks, point by point, as a new stack. The mean
   of maps of angles is circular, as in **Binning**. For points where a chunk
   has no value see :ref:`empty-pixels`.

``t profile`` and ``t–z map``
   The mean (or sum) of the selected region for every chunk, on the layer
   shown, or for every layer and chunk as one image. Pixels without a value
   are missing from a sum; athina says so when their number is not alike
   everywhere.

``Combine stacks → 4D``
   Joins the stacks selected in the Data Browser into a 4D dataset. When one
   map of angles runs from −180 to 180° and another from 0 to 360°, all get
   the range of the first, and the status bar says so; so do **Make stack**
   and **Insert**. A phase that goes on beyond one turn stays as it is.

Explore
-------

``Save view`` (key **⇧S**)
   Stores the current pan/zoom view for the active image.

``Apply view`` (key **S**)
   Applies the saved view to the active image. Hold Shift to apply it to all
   visible image windows.

``Get settings``
   Keeps four display settings of the active window: the display range
   (H\ :sub:`low` and H\ :sub:`high`) with its **Lock** tick, the colormap,
   **1:1** and **Tight**. Nothing else: not the window size, **Auto** or
   **µ±3σ**, or **Hist**. New windows are not changed; they open with the
   defaults in **Preferences**.

``Set settings`` (key **⇧C**)
   Gives the active window, whatever image it shows, the range and **Lock**
   tick kept with **Get settings**, and the colormap, **1:1** and **Tight**. With **Lock** off, the
   range holds until you change the layer or show other pixels. A class map
   keeps its class colors. Hold Shift when you click to apply them to all
   visible image windows.

``Linked view``
   Links two calibrated image windows so panning, zooming or changing the
   layer in either window updates the other. Layers go together by their
   number.

``Overlay``
   Two images on each other: fade, wipe, blink or their difference; the second
   one can be moved onto the first and saved (:ref:`overlay`).

``Stitch Images``
   Images of neighbouring regions as one large map: places found or set by hand,
   overlaps blended (:ref:`stitch-images`).

``RGB composite``
   Three maps of one area in one image, as red, green and blue, or as eight
   overlap classes with their areas; starts from the Data Browser selection
   (:doc:`how_to_rgb_composite`).

``Rotate (meta)`` / ``Undo rotation``
   Turns the camera's image to the lab (**Image > Geometry > Rotate by FoVRot**), with
   the dataset's FoVRot (or FOV Rotation) metadata, as Igor athina's "Rotate
   and scale from metadata". The camera flips the vertical axis of the lab's
   view and turns it by FoVRot; the command does the same once more, which
   undoes it: the rows are reversed (top and bottom swap), then the image
   turns by FoVRot, counter-clockwise as displayed (−13° turns it 13°
   clockwise). The image then shows the sample as the light sees it. (**Fit
   XMLD map** does this itself, :ref:`xmld-map`.) The image grows to hold the
   corners, as with ``Rotate image…``; the pixels outside the original are
   empty (NaN). A backup is kept, and the button becomes ``Undo rotation``,
   which restores it, when the rotation is the only change since the backup.
   With another one before it (a filter, say) the button stays
   ``Rotate (meta)``: ``Restore from backup`` would undo both. The
   command is for images as the camera took them. When the history says that
   an image was flipped or turned since (the stack that **Fit XMLD map** turned,
   say, or its maps), athina asks first: in the lab already, it would leave it,
   and one that was only flipped would be flipped back.
   A map of angles (units degrees or radians) takes each pixel's angle from the
   nearest source pixel: interpolating angles mixes them across the wrap,
   where +89° and −89° (two axes 2° apart) came out near 0°. Its values stay
   what they were.

``Measure distances``
   Opens the panel **Image measurements** for the image or plane profile in
   front (key I): distances and angles between cursors, a scale, real or
   reciprocal, and marks on the image; see :ref:`measuring`.

Scale bar and color wheel
   Added with the drawing tools (⌘T > **Scale bar…** or **Color wheel…**),
   where they can be moved, resized and removed like the other drawing
   objects; see :ref:`drawing`.

Magnetism and ferroelectric tools
---------------------------------

``XMC(L)D``
   Calculates ``(w1-w2)/(w1+w2)`` from two selected images or stack layers.
   Two datasets selected in the Data Browser take priority. Otherwise, when the
   front graph is a two-layer stack, the button or ``X`` uses its first layer as
   ``w1`` and its second layer as ``w2``, and saves the result as
   ``<name>_xmcd``. The result's **History** names the images that were ``w1``
   and ``w2``: the datasets the stack was made from, or the files it was
   loaded from. **Combinations**, **Split stack** and **Random sample** keep
   the names of their images too. From the menu they work on the stack in front;
   from the Operations Panel, or with the Data Browser in front, on the stack
   selected there.

   **Leave out dark pixels**, under these buttons, empties the result where there is too
   little light for a ratio, for this and the following commands
   (:ref:`leave-out-dark-pixels`).

``iXMC(L)D``
   Opens the interactive XMCD calculator with factor, drift, histogram, sum,
   statistics, and warp controls.

``Combinations``
   Calculates all pairwise XMC(L)D combinations in a stack.

``Pair labels``
   Shows or hides pair metadata for combination stacks.

``Split stack``
   Splits a stack into two sequential groups, averages each, and calculates
   XMC(L)D. With a layer that has no values the result has none either; the status
   bar names the layer, here and for ``Random sample`` when a sample took it. Remove
   it and calculate again.

``Random sample``
   Averages two random layer samples and calculates XMC(L)D while recording the
   sampled indices and seed. Up to half of the layers in each average, the two
   have no layer in common, and the result of layers taken alike shows the noise
   of such an average. Above half, some layers are in both averages and cancel:
   the result is quieter than the real noise, down to zero with all layers.

``Segment``
   Segments magnetic or ferroelectric domains from a suitable map. The status bar
   and the History give the threshold found and the share of the pixels in each
   class: check them. Pixels without a value have the number 0 in the map, also where
   **Fill holes** fills a hole around them.

   **Signed +/-, with a neutral area** is for an image with a neutral area. It splits the absolute
   value: pixels above the threshold are positive or negative domains, those below
   it are neutral, and so is a pixel that is exactly zero. The image must be centred on zero (**Zero in ROI** in Interactive
   XMC(L)D), and smoothed when the noise is as large as the signal. *Without* a
   neutral area it cuts the domains themselves, and a third or more of them is
   called neutral.

   **Two kinds +/-, nothing neutral** is for an image with only + and − domains: one border
   between the two, wherever zero is, and every pixel is one or the other. *Negative* is
   the darker kind then, *positive* the brighter one. Patches below the minimum size are
   given to the domain around them. An image with one kind only is cut in half all
   the same: look at the result. The status bar says when the two hardly stand apart.

   **Bright domain mask** has the same border, with the darker kind as background;
   **Dark domain mask** is the same the other way round. **Connected
   bright domains** numbers the patches of bright pixels: pixels that touch at
   a side are one domain, two patches that touch only at a corner are two
   (Particle analysis takes them as one).

``Polar plot``
   Builds a domain polar profile from angle and radius datasets.

``Angle histogram``
   Counts the pixels of the active angle map per direction and draws them as
   a rose in the image's colors. It follows the image's layer, ROI and
   levels; see :ref:`angle-histogram`.

``Arrow map``
   Draws an angle map as arrows on the front image window, one per block of
   N × N pixels: the circular mean of the block, double arrows for a 180°
   period such as the XMLD angle. See :ref:`arrow-map`.

``Fit XMLD map``
   Turns a stack of XMLD images, one for each angle x of the light's linear
   polarization in the lab, to the lab (``FoVRot``, ``Flip y-axis``,
   ``Flip x-axis``), fits every pixel, and maps the light's angle where the
   signal is largest (or smallest). The map's angles are the directions seen
   on it. With ``FoVRot turns the`` > ``Color wheel and arrows`` the image is
   flipped but not turned, and the wheel and the arrows are turned instead.
   :doc:`how_to_xmld_map` explains it all.

   The default model is ``K0 + K1*cos(2*(x - K2))`` with ``K1 >= 0`` and
   ``-pi/2 < K2 <= pi/2`` (the signal has a 180 degree period): K2 is the
   angle of the largest signal. **Map the angle of the** > **Smallest
   signal** writes ``K0 - K1*cos(2*(x - K2))``. In a model with K2 beside 2x,
   such as ``K0 + K1*cos(2*x + K2)``, K2 goes round once in 360 degrees: write
   ``K2 > -pi`` and ``K2 <= pi`` there (the dialog reminds you), or half of the
   angles are not found. These, and every model that
   is K0 plus K1 times a sine wave of 2x with its phase set by K2, however
   written, such as ``K0 + K1*sin(2*(x + K2))``, ``K0 + K1*cos(2*x + K2)``,
   ``K0 + K1*sin(x + K2)^2`` (``sin(u)^2 = 1/2 - cos(2u)/2``) or
   ``K0 + K1*cos(x - K2)^2``, are solved exactly by linear least squares in
   1, cos 2x and sin 2x: the best fit, with no starting values. Other
   models use iterative fitting, which takes much longer. It starts from the
   usual values and from the exact two-fold fit with the phases K2 that
   describe the pixel best, up to five starts in all, and goes on from the
   other end of K2's range when K2 ends at one; the best fit is kept. So are
   fitted the pixels whose exact fit lies outside a ``K0`` bound or the ``K2``
   bounds, also from that fit moved inside the bounds and from the two best
   waves the bounds allow. Pixels with nothing to
   fit (the empty corners of the turned stack, the same value in every layer,
   or fewer than three different light angles) are left out, and stay empty in
   the maps.

   The angles are the first angle plus a step per layer, or, with ``List each
   angle``, one typed for each layer (ticked with the stack's own angles
   when they are not evenly spaced). ``Fit angles`` shows the angles the fit
   uses, on one line (it wraps only when the dialog is too narrow for it).
   Press ``Abort`` in the progress dialog to stop a running fit: nothing is
   saved then.

``Inspect XMLD fit``
   Shows how the fit describes the data, one pixel at a time. Cursor A
   appears on the image of the fit in front (the fitted stack, which is
   ``<stack>_lab`` when the fit turned it, ``<stack>_flipped`` when it only
   flipped it, or one of its maps), else on the
   angle map, and the ``Interactive fit of <dataset>``
   window shows the pixel's measured points (red) and fitted curve (blue).
   The line above the graph reads the pixel (p, q), the fitted parameters
   (K2 in degrees) and χ². Drag the cursor, or move it with ⌥ and the arrow
   keys, to see another pixel. ``Save`` adds the points and the curve to
   the current data folder as ``<dataset>_p<p>_q<q>_data`` and ``_fit``.
   Each records where the fit comes from (the fitted stack and the fit's
   maps), the fit function, constraints and angles, the pixel, and the
   coefficients, χ² and whether the fit succeeded (the Data Browser's
   History). Closing the window removes the cursor; removing the cursor
   (⌘I, or the × of its bar) closes the window, and so does turning its
   image, or moving its pixels in the console. Cut, reversed or given another
   scale, the image keeps the window. The fit is the one of the
   selected dataset, else of the image in front; otherwise athina asks.

STXM
----

``I₀ from`` and ``Calculate OD``
   The optical density OD = −ln(I/I₀) of the target stack, with I₀ from an
   ROI on an empty area (draw it before or after pressing), a value or a
   dataset (a spectrum, an image or a stack); saved as ``<name>_od``.

``From``, ``Pre-edge``, ``On-edge``, ``Average`` and ``Make element map``
   OD(on-edge) − OD(pre-edge) of an OD stack, or −ln(I_on/I_pre) of
   intensities, each side averaged over ± layers; **Shown** takes the layer
   the window shows. Saved as ``<name>_map``.

``Reference fit…``
   Every pixel of an OD stack as a sum of known spectra (files, ROIs or
   saved spectra), by least squares: a map per reference, in nm or as an
   amount, the residual, and if asked the standard errors, saved in a new folder
   (:ref:`stxm-reference-fit`).

``OD spectrum``
   The Z-profile of the ROI on the target.

``RGB composite``
   Up to three maps in one image (:doc:`how_to_rgb_composite`).

More: :doc:`how_to_stxm`.

.. _waves-tab:

Make/Edit data
--------------

Igor Pro's **Data** menu for athina's datasets ("waves"), also in the menu
**Data**: 1D waves are
profiles, 2D waves images, 3D waves stacks and 4D waves stacks of chunks,
with rows, columns, layers and chunks along x, y, z and t, as in the
console (:doc:`console_guide`). The line at the top names the current data
folder and the waves selected in the Data Browser, which the dialogs start
from.

Each button opens a dialog like Igor's. Its command shows at the bottom as
it would be typed: **Do It** runs it in athina's Igor console, so the result
is what the command gives there, and the console keeps it in its history;
**To Console** puts it on the console's command line; **Copy** copies it;
**Help** opens the console guide at the operation. An error (a name already
taken, a size that does not fit) shows under the command and the dialog
stays open.

**Create**
   **Make…**: up to eight new waves in the current data folder, with their
   dimensions and sizes, number type, **Complex** (single or double
   precision) and **Values =**, an optional expression of
   ``p q r s`` (indices) and ``x y z t`` (scaled) that fills them
   (``Make/N=(256,256) img = gauss(x, 128, 20, y, 128, 20)``).
   **Duplicate…**: a copy under a new name. **Concatenate…**: the waves
   chosen, in the list's order, joined into one (a new dimension when they
   have one size, unless **/NP**); images become layers at their own z value,
   such as the photon energy, and the layers of stacks keep theirs. **Split…**: the columns of a 2D wave, the
   layers of a 3D one or the chunks of a 4D one as waves of their own,
   ``<base>0``, ``<base>1``…, optionally with fewer dimensions, in another
   data folder, with the scaling copied and each layer at its own z value
   (``SplitWave``).

**Size and type**
   **Redimension…**: add waves to the table, then change their rows,
   columns, layers and chunks (0 ends the dimensions), precision, and
   **Type** (Complex adds a zero imaginary part; Real drops the imaginary
   part, as Igor does); **Reshape** keeps the values in their order in the
   new shape (/E=1). Only what changed goes into the command.
   **Set Equal Lateral Dimensions…** (also **Image > Geometry > Equal Lateral
   Dimensions…**): select two or more images, stacks or
   4D datasets in the Data Browser; each is cropped in place to the fewest
   rows (x) and the fewest columns (y) among them, so that they line up
   pixel for pixel. Choose where the pixels go from: **Start** (the first
   rows and columns, at the smallest x and y, also of a dataset stored from
   high to low), **End**, or **Both ends** (half at each end, an odd
   one at the end); the table shows what each dataset loses before
   anything changes. Layers and chunks are kept, and the pixels that stay
   keep their x and y (Delete points keeps the start instead). It is not an
   Igor command, so it makes no console line: **Keep a backup of each
   dataset** (off unless you ticked it last time) keeps ``<name>_undo`` for
   **Restore from Backup**.
   **Rotate…**: shift the values by a number of points, wrapping around.
   **Insert points…** and **Delete points…**: rows, columns, layers or
   chunks, with the value of inserted points. On an unevenly spaced axis
   (photon energies with fine steps at the edge) every point that stays
   keeps its own value; an even axis keeps its start and step, as in Igor.

**Values**
   **Compose expression…**: set a wave or a variable from an expression,
   with ``=``, ``+=``, ``−=``, ``*=`` or ``/=``; the **Insert** menus add
   operators, the console's functions, waves, variables and ``p q r s x y z
   t``. **Test** calculates the result and gives its size and range
   without storing it. A new variable is declared (``Variable scale =
   2*pi``). Igor's Create formula (a dependency) is not offered: athina has
   no dependent waves. **Unwrap…**: undo ``wave = mod(wave, modulus)`` in
   1D waves, such as a phase (``Unwrap 2*pi, phase``). **Change Scaling…**:
   start, step, end, units and labels of the axes of several waves at once
   (:ref:`Change Scaling <change-scaling>`).

**Names**
   **Rename…** and **Kill…** (the console's **Undo** brings killed waves
   back).

Make and Redimension make complex waves of any dimension; a complex 1D
wave opens as a complex curve (:ref:`complex-curves`).


