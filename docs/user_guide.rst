More tasks
==========

Short recipes beyond the :doc:`Basics <index>`: curves, alignment, image
processing, magnetism, export and troubleshooting. The Basics pages cover
:doc:`importing <basics/importing>`, the :doc:`Data Browser
<basics/data_browser>`, the :doc:`image window and mouse <basics/image_window>`,
:doc:`profiles <basics/z_profile>`, :doc:`XMCD <basics/xmcd>`,
:doc:`Spaces <basics/spaces>` and :doc:`shortcuts <basics/shortcuts>`.

Menus and panels
----------------

The menu bar is **File**, **Edit**, **Data**, **Image**, **Profiles**, **Analysis**, **Graph**,
**Window** and **Help**:

* **Edit** has Undo, Redo and Preferences.
* **Data** is Igor Pro's Data menu: Make, Duplicate, Concatenate, Split, Redimension, Rotate,
  Insert and Delete Points, Compose Expression, Unwrap, Change Scaling, Rename and Kill
  (:ref:`waves-tab`), with Convert Angles to k and **4D Data**.
* **Image**: **Layers** (insert, append, extract, save, remove, unpack), **Geometry** (flip,
  rotate, binning, resampling, partition, equal lateral dimensions), **Normalise and
  Background** (with Centre Histogram, Flatten and Robust PCA Background), **Drift
  Correction** (the panel (D), Drift, Auto Drift, Apply Saved Drift; the
  steps of manual drift are in the panel), **Filters** (with threshold, edges, second
  derivative and FFT) and **Convert** (color and complex data); then Make Copy, Average Stack,
  Calculate, Stitch Images, RGB Composite, Repeat Processing and Restore from Backup.
* **Profiles**: Z, line, plane and XPS profiles, the saved profiles of the image, and **Draw ROI**.
* **Analysis**: **Magnetism** (XMC(L)D and its variants, XMCD Sum Rules, the XMLD fit, the
  magnetization map, and **Domains**: segmentation, polar plot, angle histogram, arrow map),
  **Spectra** (expression, normalise, smooth, baseline, background, stitch), Peak Fitting,
  Quantify, the Photoemission Database, Spectral PCA, Particle Analysis and **STXM** (OD,
  element maps, the reference fit, the OD spectrum, an RGB composite).
* **Graph** is for what a graph or an image window shows: Plot Y vs X (:ref:`plot-y-vs-x`),
  **Axes…**, **Text…** and **Legend** (:ref:`axes-legend`), the contrast panel, **Display Settings** (views,
  display ranges, Square Image), Info Cursor, Drawing Tools, **Measure Distances** (I), Linked View (checked
  while the front image is linked), Overlay, Slice Viewer, New Figure and Figures, the pages for
  a paper (:ref:`figure-page`), **Duplicate Graph** (⇧D: :ref:`duplicate-graph`), and Save Graph
  and Saved Graphs, which opens a saved graph again as it was (:ref:`saved-graphs`).
* **Window**: the front window and its title, Spaces, Background Tasks, the Data Browser, the
  panels, **Scripts** (the notebooks, your macros, the Python console and the Jupyter kernel)
  and the open windows.

**Average Stack…** asks whether to keep the stack or to delete it (the key **A** averages at
once and keeps it), and **Partition…** whether to crop every layer or only the one shown.

Entries show their key and act on the front image window (Analysis > Spectra
on the front graph); an entry that does not apply is greyed out (the 4D
entries need a 4D stack, Plot Y vs X two curves selected in the Data Browser,
Domain Polar Plot two images, Saved Profiles a saved
profile of the front image, XMCD Sum Rules two spectra of eight energies or
more). On Windows and Linux a click on the menu bar brings the Data Browser to
the front: its entries are for the window that was in front before, or for the
Data Browser's selection once you clicked in the Data Browser itself.

On Windows and Linux you can arrange the menus. Right-click a menu's title
to move it left or right, to a second row, or to hide it (**Show Hidden
Menus** brings it back). **Arrange Menus…** lets you drag the menus along
the rows, from one row to the other and onto the **Hidden** shelf, which
shows under them while you arrange; menus do not open meanwhile, and a gap
shows where a menu will land. **Done** or Esc ends it; **Reset** (or **Reset
Menus** in the right-click menu) brings back the menus as athina comes.
File, Edit, Window and Help stay where they are. Your arrangement is kept.
The second row shows only when it has menus: those you moved there, and the
last ones of a top row that is too wide for the Browser, until it is wider.
A hidden menu's commands keep their keys and stay in **Search Commands** (⌘K)
and the panels.

The panels hold the same commands as buttons, with their settings.
**Window > Operations Panel** opens the Operations panel, with the image
tools in tabs (Profilers, Drift, Processing, Explore, Magnetism, Make/Edit
data). **Window > Panels** opens each tool on its own (Profilers, Drift
Correction, Image Processing, Explore, Magnetism, STXM, Make/Edit Data) and
the **1D** and **4D Data Processing** panels. **Image > Drift Correction > Drift
Correction Panel…** (D) opens the drift panel, too.
**Preferences > Workspace > Tabs in the Operations window** chooses the
Operations panel's tabs: STXM, 1D and 4D data processing can join them, and
any tab can be left out; a tab left out still opens on its own from Window >
Panels. A panel opened on its own goes back into the Operations panel when
its window is closed, if it is one of its tabs; **Window > Operations
Panel** brings them all back. Tools act on the front image window or the
Data Browser selection: check the **Target** line at the top of a panel.

Every window stays a window of its own; the **Window** menu moves between
them. **Minimize** (⌘M) and **Zoom** act on the front window, **Window Title…**
(⌘Y) gives an image window or a graph a title of your own
(:ref:`window-title`), **Spaces** and **Background Tasks** open their panels,
**Data Browser** (⌘B) brings the Data Browser to the front or opens it again
(on a Mac it closes like any other window: :ref:`close-data-browser`),
**Operations Panel** and **Panels** open the panels of buttons and settings
described above, and **Bring All to Front** puts every athina window in front of
other programs. Below them every open window is
listed by its title — the Data Browser, the image windows, the graphs, then
the other windows — with a tick on the front one: choose one to bring it to
the front (a minimized one comes back from the Dock). The **Help** menu opens
the online manual, **Keyboard Shortcuts** (⇧⌘H), **Search Commands…**
(⌘K: :ref:`command-search`), **Commands** (favorite and recent ones, and the keys to
change), **What's New in athina** (:doc:`whats_new`) and **Report a Problem…**
(:ref:`report-a-problem`); on macOS its search field finds any menu entry.

.. _report-a-problem:

Report a problem
~~~~~~~~~~~~~~~~

**Help > Report a Problem…**, and **Report…** in the message of an unexpected
error, ask what you did and what happened. athina adds its version, your system
and the last error since it started, and takes the names of folders and files out.
Read it before you send it, and change what you like: a name that does not look
like one, of a dataset say, can still be there. **Send E-mail** opens your mail program with the text; add a screenshot
there if it helps, and send it. **Copy Text** is for mail in the browser. athina
itself sends nothing. All errors are also in the log file: ``pyathina.log`` in
``~/Library/Logs/pyathina`` on a Mac, ``%LOCALAPPDATA%\pyathina\logs`` on Windows and
``~/.local/state/pyathina`` on Linux.

Compare and measure images
--------------------------

**Graph > Overlay** lays two images on each other, to fade, wipe or blink
between them, see their difference and move one onto the other
(:ref:`overlay`). **Image > Stitch Images** joins images of neighbouring regions
into one large map (:ref:`stitch-images`).

In the **Explore** tab, **Linked view** couples two calibrated windows with
matching X/Y units: pan, zoom or change the layer of either one. Giving one of them other units
(**Change Scaling…**) unlinks them. **Save view / Apply view** (**⇧S** /
**S**) reuses a view; **Get settings / Set settings** (**⇧C**) gives another
window the display range with its **Lock**, the colormap, **1:1** and
**Tight**. Hold Shift on **Apply view** or **Set settings** for all visible image
windows.

**Measure distances** (key **I**) opens the panel **Image measurements**: drag the
cursors or type their places, read the distance and the angle, set a scale, and mark
the result on the image (:ref:`measuring`). **⌘T** opens the drawing tools for text, arrows and
shapes on the image or graph in front, a calibrated scale bar and a color wheel (a key for maps
of angles) (:ref:`drawing`). Double-click the numbers of an axis, its title or a name in
the legend to change how it looks (:doc:`how_to_axes_legend`).
Its **Set scale** does not rewrite dataset coordinates. More:
:doc:`how_to_display_export`, :doc:`how_to_profiles`.

XPS profiles
------------

**Plot XPS profile** (Profilers tab): place the Low KE and High KE crosshairs,
set STV/EPP, and supply photon energy and work function for binding energy.
**Presets > Save current parameters** keeps the settings with the experiment;
right-click images in the Data Browser and choose **XPS profiles from saved
settings** to profile them all the same way. See :doc:`profilers`. **Stitch
Layers…** makes one wide spectrum from layers at several start voltages
(:ref:`stitch-spectra`).

Process a curve
----------------

Activate a line, Z, XPS, or saved profile window, then open **Window >
Panels > 1D Data Processing** (its commands are also in **Analysis >
Spectra**) and check its target. Use **Expression** for arithmetic,
**Mean = 1 / Mean = 0** for offsets and normalisation, or the region controls
for normalisation over a chosen range. Review the curve and press **Apply**
in the operation controls.

Choose a smoothing algorithm and its parameters, then **Smooth**. **Baseline...**
opens baseline controls; **Background...** offers linear, Shirley, and Tougaard
backgrounds. Inspect the chosen range and background before accepting a
subtraction; save the profile you intend to keep. These operations change the
curve values, unlike **Style**.

Fit peaks
---------

**Process ▾ > Peak fitting…** in a profile window (or **Peak fitting...**
in **1D data processing**) fits the curve with
peaks (Voigt, Gaussian, Lorentzian, Doniach–Šunjić), doublets, XAS edge steps
and a fitted Shirley, linear or constant background, with an error for each
value and the area of each component. More: :doc:`how_to_peak_fitting`.

Align a stack
--------------

Select and display the stack. In drift controls, choose a **Reference frame**
with a recognisable feature. Start with **Correlation**, or use **Phase** for
translation-only alignment. Draw a rectangle around a stable region and enable
**Use ROI** if unrelated areas interfere. Press **Drift correction**, then step
through the corrected stack to check registration and edge artefacts.

Use **Cumulative** when gradual changes make neighbouring frames easier to
match than a distant reference. **Auto drift correction** selects stable ROIs.
Enable rotation, scale, or skew only when those changes are expected. Save
correction metadata if you want to inspect or reapply it with **Apply saved**.

For manual alignment, enable **Manual drift**, place the cursor on a feature
in the reference layer, and **Set anchor**. On each other layer, move the cursor
to that same feature and press **Drift image**. **Click + advance** speeds up
repetition. **Restore from backup** is available when an automatic backup
exists; it is not a general undo history. More: :doc:`how_to_operations`.

Process images and stacks
--------------------------

Select the dataset, choose an operation, set its scope/parameters, and inspect
the output before the next step. Check **History** to confirm what was applied.

**Image > Repeat Processing…** makes the steps a dataset's history records
again on other datasets, such as a series of stacks. Choose the dataset under
**From** and tick its steps: binning, resampling, Flip Stack, Rotate, Rotate by
FoVRot (each dataset's own), filters, Flatten background, Threshold and Edges.
Steps that depend on more than their settings, such as a drift correction or
a fit, are greyed (their tooltip says why), and a line below the list names
them: the other steps are made on each dataset as it is. After such a step,
a step made on one layer starts unticked, since its layer number may be
another layer there. Steps on complex values repeat too: extracting the
magnitude, phase or another part (the steps are in the history of the
dataset extracted), Remove phase ramp (each dataset's own fit), and tools
run on the part a window showed; the list then holds the complex datasets,
since that is what the first step takes. Tick the datasets under **Repeat
them on**, with a click on each (the Data Browser's selection is ticked). Each
gets a new dataset
beside it, named with **New names end with** (``_proc``), with the steps made
in order and on every chunk of 4D data; the datasets themselves do not
change. A step made on one layer acts on the same layer number. A Gaussian
filter or a rotation that an older athina made otherwise than this one is
repeated as it was made; where the history does not tell, the step says so.
**Cancel** stops after the step being made, and then no dataset is made.

.. list-table:: Choose the operation for your task
   :header-rows: 1
   :widths: 28 72

   * - Task
     - Controls and interaction
   * - Keep part of a stack
     - **Extract range** selects layers; **Save layer** keeps the current one.
       **Insert before layer**, **Append to stack**, and **Remove** edit layers.
   * - Reduce or reorder
     - **Average stack** combines layers; **Flip stack** reverses their order.
       **Rotate axes** changes which axis is treated as the stack direction.
   * - Work with 4D data (a series of stacks)
     - The **Chunk** slider and **All chunks** in the image window, and the
       **4D data processing** panel: extract, split, remove, swap z ↔ t,
       average, t profile, t–z map (:doc:`basics/four_d`).
   * - Crop or resize
     - Draw a marquee (or a rectangle ROI), then **Partition wave** or
       **Partition layer**; or use **Partition region** in the marquee menu.
       **Binning** averages neighbours; **Resampling** interpolates a new grid.
   * - Correct intensity
     - **Normalise by image / line** divides by a compatible reference.
       **Calculate** uses sources ``w1`` and ``w2`` in an expression;
       **Interactive** provides interactive comparison.
   * - Remove background or noise
     - **Remove background**, flattening, and **Filter** address different
       backgrounds/noise. Compare the result with the source to check features.
   * - Find structures
     - **Threshold** builds masks; **Edge detection** highlights boundaries.
       These outputs represent selections/features rather than raw intensity.
   * - See where three elements overlap
     - Select three maps, right-click > **RGB composite…**: red, green and
       blue, or eight overlap classes with their areas
       (:doc:`how_to_rgb_composite`).

To see the spatial frequencies of an image or of every layer of a stack,
press **FFT** in Stack/image operations (⇧F): ``<name>_fft`` holds the
Fourier transform magnitude, zero frequency in the centre, with axes in
1/(the image units). Draw a marquee first to transform only that region.

For periodic noise, open **FFT filtering**, choose remove or allow selected
frequencies, draw circles/freehand masks on the Fourier view, and **Apply
filtering**. Inspect the image, adjust with **Undo shape / Clear mask**, then
**Save image** to keep the derived result. Detailed controls:
:doc:`how_to_operations`.

Magnetism and angular maps
--------------------------

XMC(L)D and interactive XMCD: :doc:`basics/xmcd`. **Sum rules** gives the
orbital and spin moments from two helicity spectra (stacks or z-profiles):
:doc:`how_to_sum_rules`.

For a stack of XMLD images at several angles of the light's polarization,
choose **Fit XMLD map**. Give the light's angles as they were set (**List each
angle** takes angles that are not evenly spaced), and check **FoVRot** and the
flips: athina turns the stack to the lab, then fits it (or it turns the color
wheel and the arrows instead of the image). The map shows, for
each pixel, the light's angle where its signal is largest, as a direction on
the image; :doc:`how_to_xmld_map` explains it step by step. **Inspect XMLD
fit** puts cursor A on the map and shows the fit of the pixel under it;
**Save** keeps the points and the curve, with the fit's parameters.
For a stack of XMCD images with the light from three or more directions, **Magnetization
map** gives the direction and the size of the magnetization in every pixel, and tells how
well they are known: :doc:`how_to_magnetization_map`.
**Segment** separates domains; **Polar plot** combines an angle map with a
matching radius map; **Angle histogram** counts the pixels of an angle map
per direction, as a rose that follows the image; **Arrow map** draws it as
arrows on the image, one per block of pixels. Choose angle units and
periodicity before interpreting the plot. More: :doc:`how_to_xmcd_domains`.

STXM stacks
-----------

For transmission stacks the **STXM** panel (**Window > Panels > STXM**) calculates the optical density
OD = −ln(I/I₀), with I₀ from an empty area, a value or a dataset, and element
maps, OD(on-edge) − OD(pre-edge). **Reference fit…** fits every pixel with
the known spectra of the materials, for a map of each in nm. Up to three
maps then go into an **RGB composite** with their overlap classes. More:
:doc:`how_to_stxm`.

Experimental analysis
----------------------

Each tool is its own entry in the **Analysis** menu (Robust PCA background: **Image >
Normalise and Background**); they are still under development. They open on the front image window's dataset, or on the
Data Browser selection when the Data Browser is in front.

* **Spectral PCA / clusters**: start with an aligned stack, choose layer range
  and signal normalisation, then **Calculate PCA**. Inspect eigenimages,
  eigenspectra, and scree plot before choosing significant components. Set a
  cluster count, **Calculate clusters**, inspect spectra/maps, and save results.
  Colors identify clusters, not chemical species. See :doc:`how_to_spectral_pca`.
* **Robust PCA background**: run a low-rank/sparse decomposition, compare both
  components, and save the sparse foreground or low-rank background you need.
  This is a separate tool from spectral PCA.
* **Particle analysis**: choose bright/dark particles and threshold/cleanup
  settings, then **Update**. Inspect the label overlay and table,
  especially touching/border objects. **Save map** retains the result;
  **Export CSV** exports measurements.

Robust PCA background, Particle analysis and FFT filtering stay open while
you process their image: **Run**, **Update**, **Apply**, **Save** and **Export CSV** take the
values it has then, and the window shows them. (After a change, Robust PCA is
to be run again before it saves.) Spectral PCA works on a copy, and so do Interactive
XMCD and Interactive image calculation, which say so when a dataset was changed.

These tools are experimental; inspect outputs against the source before
quantitative use. Parameters and saved analysis metadata are described in
:doc:`data_model` and :doc:`provenance`.

Save, export, and resume
------------------------

Use **File > Save Experiment** for the full project, or **Save Experiment
As...** for a separate copy. Autosave and crash recovery: :doc:`basics/saving`. **File > Open Recent** resumes recent
projects. **Revert Changes...** returns to saved experiment state; review its
confirmation because unsaved work will be discarded.

For a figure, use **Copy** in the image window or ⌘C in any graph or image
window: it copies the figure with axes. For dataset
interchange select the item and choose **File > Export > Image/stack...**; for curves
choose **File > Export > Export Profiles…** (:ref:`export-profiles`). Rendered figures reflect contrast and
annotations. Choose numerical TIFF output when you need image values rather
than the displayed colors. More: :doc:`how_to_display_export`.

Notes and notebooks: :doc:`basics/metadata`. Window groups:
:doc:`basics/spaces`. **Edit > Preferences...**
(on macOS, the application Preferences menu) sets display, plot
(:ref:`plot-defaults`), processing, workspace and saving defaults. Use **Window > Background Tasks** to inspect running work.

For spectroscopy references, open **Analysis > Photoemission Database…**,
select elements, and set BE/KE, photon energy, and work function.
For the same steps on many files, write a macro: a few lines of Python that
become an entry of **Window > Scripts**, with a window for their arguments
(:doc:`macros`). The same submenu has a console (Python, or Igor
Pro emulation) and an optional Jupyter kernel connected to the experiment. See
:doc:`xps_reference` and :doc:`scripting` for details.

When something looks wrong
--------------------------

* **Tool disabled or wrong target:** select a compatible dataset, activate its
  window, and check the panel's target/source selectors.
* **Unexpected contrast or zoom:** check **Lock** and use **Auto**; with
  **Hist** on, a marquee limits the contrast statistics to its area.
* **Wrong distances or energies:** inspect axis units/scaling before using
  measurement-only scaling; Z is not necessarily energy.
* **Missing curve or result after reopening:** interactive previews need their
  own **Save** action, followed by saving the experiment.
* **Large calculation runs out of memory:** crop, bin, or reduce the layer range;
  check the processing memory budget in Preferences.
