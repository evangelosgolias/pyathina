Everyday tasks
===============

Use this as a quick guide beside the application. Start with
:doc:`getting_started` for your first import; :doc:`data_essentials` explains
the data terminology. :doc:`visual_walkthrough` shows the main interfaces
with numbered arrows and a worked profile example. Links at the end of each topic lead to detailed controls.

Find your way around
---------------------

The **Import** window (opened with **Import** in the Data Browser or
**Window > Import...**) browses disk files; the **Data Browser** contains the
experiment's loaded data. Select a dataset to inspect it, fast double-click to display it, or slow
double-click to rename it. Use **Details** and the browser actions for metadata,
scaling, folders, and removal. Drag datasets between experiment folders to
organise them; **Edit > Undo last move** reverses the last browser move.

**Window > Operations Panel** opens image tools; **Window > 1D Operations
Panel** opens curve tools. Each operations tab can also open as its own panel
from the **Window** menu (e.g. **Window > Drift Panel**). Select the intended browser dataset and
activate the intended display before running a tool. Check its target label
and any source selectors, especially with several windows open.

To find a command, use **Utilities > Commands > Command palette...**
(Ctrl+K or Cmd+K). The same menu contains keyboard-shortcut settings,
favourites, and recent commands. Hover over unfamiliar controls for tooltips.

Import and organise
--------------------

In **Import**, **Load** imports files separately; **Load as stack** combines
compatible files into one stack. **Load ID…** searches the current root for ``*-ID-*`` filenames
and builds ``wID``. In the Data Browser, **Make stack** combines already loaded
images. Check the resulting layer order and Z coordinates in Inspector.

TIFF, Elmitec DAT, NumPy NPY, and numeric HDF5 images/stacks are supported.
For HDF5, select the dataset and check axis mapping/calibration; **File > Set
HDF Import Profile...** supplies reusable import rules. **Full HDF5 import...**
imports a hierarchy. Use **File > Open Igor Pro .h5xp ...** for Igor HDF5
experiments. **Browse…** in the Import window opens a separate experiment browser; drag wanted
datasets or folders into your experiment.

Create folders with **New data folder**, then **Set current folder** before
loading more data. **Remove** removes an item from the working experiment;
save deliberately after reviewing removals. Format details: :doc:`file_formats`.

View, compare, and measure images
---------------------------------

Scroll over a stack to move through layers; Shift-scroll zooms.

Images and graphs use Igor-style mouse handling. The marquee is a temporary
selection: nothing changes until you pick an item from its menu.

* **Drag** draws a marquee (dashed rectangle). Drag inside it to move it;
  click outside it to remove it.
* **Click inside the marquee** for its menu: **Expand**, **Horiz Expand**,
  **Vert Expand**, **Shrink** (also horizontal/vertical), **Autoscale** and
  **Previous view**. On images it also offers the Igor athina marquee items:

  - **Z-profile**: the marquee becomes the ROI and the z-profile opens.
  - **Save ROI**: the marquee becomes this image's ROI and is remembered in
    the experiment; **Apply saved ROI** (also in the right-click menu) puts it
    on any other image with the same axis units.
  - **ROI stats**: Igor ``WaveStats`` of the region on the shown layer
    (points, NaNs, mean, sum, standard deviation, SEM, RMS, skew, kurtosis,
    minimum and maximum with their positions), in a window you can copy from.
  - **Partition region**: a new image ``<name>_PART`` cropped to the region on
    all layers, trimmed to an even number of rows and columns.
    **Partition square region** makes it square (shorter side, made even).
  - **Save current view**: a new image ``<name>_view`` of everything visible.
  - **Auto contrast here**: levels from that area, held with Lock until you
    press **Auto**.

  On profile graphs the **Trace calcs** sub-menu works on the marquee's
  x-range: **Pull to zero** (subtract the mean), **Normalize to one** (divide
  by the mean), **Maximum to one** (divide by the maximum), **Normalise to
  profile…** (``w1 / w2``, with w2 a profile dropped on the graph) and
  **Custom calculation…**. Results are new profiles; the original is kept,
  so Igor's Backup/Restore traces are not needed.
* **Click inside the ROI** (rectangle, circle, ellipse or polygon) for its
  menu: **Z-profile**, **Save ROI**, **ROI stats**, **Partition region**,
  **Partition square region** and **Remove ROI** (region items need a
  rectangle). Drag it to move it; an open z-profile follows. Zooming never
  changes the ROI, and the ROI never changes the contrast.
* **Double-click** empty space to autoscale (images fit tightly). The
  right-click menu also starts with **Autoscale** and **Previous view**.
* **Option(Alt)-drag** or middle-drag pans.
* **⌘A** autoscales the image or graph under the mouse and **⌘Z** returns to
  the previous view; zooms, pans and autoscales are remembered (up to 50
  steps).

**Auto** sets
contrast from the visible image (the ROI is not used). **µ±3σ** uses
mean ± three standard deviations. With **Hist** on and a marquee drawn, both
are calculated from the marquee area instead; the new levels apply to the
whole image. **Hist** reveals numerical limits and
**Lock**, which holds contrast steady when comparing layers. **1:1** gives equal
screen spacing to equal X/Y coordinate units; **Tight** reduces plot margins.

In Explore Images, use **Linked view** for two calibrated windows with matching
X/Y units. Pan or zoom either to compare the same region. **Save view / Apply
view** reuses a view; **Grab default / Apply settings** reuses display settings.
Hold Shift on the apply buttons to apply to all visible image windows.

Use **Measure distance** or **Measure angle**, then drag the coloured cursors.
**Mark distance / Mark angle** keeps an annotation. **Edit markings** lets you
edit existing markings; **Clear markings** removes them. **Add scale bar...**
adds a calibrated reference length. Check dataset calibration first; measurement
**Set scale...** does not rewrite dataset coordinates. More:
:doc:`how_to_display_export`, :doc:`how_to_profiles`.

Draw and save profiles
----------------------

See :doc:`profilers` for how each profiler samples data, live updates, width,
averaging, and energy calibration.

In Profiler, choose a **Draw** shape and place it on the active image. Yellow
marks the selected drawing tool. For a quick rectangle, drag a marquee and
choose **Z-profile** or **Save ROI** from its menu. Click inside an ROI for its
menu (**Z-profile**, **Remove ROI**). Drag line endpoints or
the line body to adjust a line.

* **Plot z-profile**: draw an area, choose mean or summed ROI intensity, and
  inspect one value per layer. Rectangles, circles, ellipses, and polygons work.
* **Plot line profile**: draw a line and adjust **Profile width** for spatial
  averaging across it.
* **Plot plane profile**: draw a line through a stack to show distance versus Z.
* **Plot XPS profile**: place Low KE and High KE calibration crosshairs, set
  STV/EPP, and supply photon energy and work function for binding energy.

If no suitable ROI exists, the plot buttons enable drawing first. In a profile
window, **Save** keeps the result and geometry. Use **Show saved profiles** on
the source image to recover sampling locations. **Style** changes appearance;
**Compare dataset** overlays a compatible saved curve. **Measure** places two
cursors for differences on the graph. More: :doc:`how_to_profiles`.

Process a curve
----------------

Activate a line, Z, XPS, or saved profile window, then open **Window > 1D
Operations Panel** and check its target. Use **Expression** for arithmetic,
**Mean = 1 / Mean = 0** for offsets and normalisation, or the region controls
for normalisation over a chosen range. Review the curve and press **Apply**
in the operation controls.

Choose a smoothing algorithm and its parameters, then **Smooth**. **Baseline...**
opens baseline controls; **Background...** offers linear, Shirley, and Tougaard
backgrounds. Inspect the chosen range and background before accepting a
subtraction; save the profile you intend to keep. These operations change the
curve values, unlike **Style**.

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

For periodic noise, open **FFT filtering**, choose remove or allow selected
frequencies, draw circles/freehand masks on the Fourier view, and **Apply
filtering**. Inspect the image, adjust with **Undo shape / Clear mask**, then
**Save image** to keep the derived result. Detailed controls:
:doc:`how_to_operations`.

Magnetism and angular maps
--------------------------

Select two compatible images for **Calculate XMC(L)D**, which evaluates
``(w1-w2)/(w1+w2)``. **Interactive XMCD** lets you adjust the relative factor
and move a private copy of ``w2`` with arrow keys. Check **Show Sum** and
**Show stats** while aligning, then **Save XMCD**. The interactive source
images are preserved. Three-point **Warp Image** alignment is experimental.

For angular stacks, verify that Z contains the intended angles, choose
**Fit XMLD map**, review the model/settings, and run the fit. Use **Inspect
XMLD fit** on a saved result to check how the model describes the data.
**Domain segmentation** separates domains; **Make domain polar plot** combines
an angle map with a matching radius map. Choose angle units and periodicity
before interpreting the plot. More: :doc:`how_to_xmcd_domains` and
:doc:`how_to_operations`.

Experimental analysis
----------------------

Open **Window > Experimental Panel**.

* **Spectral PCA / clusters**: start with an aligned stack, choose layer range
  and signal normalisation, then **Calculate PCA**. Inspect eigenimages,
  eigenspectra, and scree plot before choosing significant components. Set a
  cluster count, **Calculate clusters**, inspect spectra/maps, and save results.
  Colours identify clusters, not chemical species. See :doc:`how_to_spectral_pca`.
* **Robust PCA background**: run a low-rank/sparse decomposition, compare both
  components, and save the sparse foreground or low-rank background you need.
  This is a separate tool from spectral PCA.
* **Particle analysis**: choose bright/dark particles and threshold/cleanup
  settings, then **Update analysis**. Inspect the label overlay and table,
  especially touching/border objects. **Save particle map** retains the result;
  **Export measurements CSV...** exports measurements.

These tools are experimental; inspect outputs against the source before
quantitative use. Parameters and saved analysis metadata are described in
:doc:`data_model` and :doc:`provenance`.

Save, export, and resume
------------------------

Use **File > Save Experiment** for the full project, or **Save Experiment
As...** for a separate copy. **Open Recent .h5 experiment...** resumes recent
projects. **Revert Changes...** returns to saved experiment state; review its
confirmation because unsaved work will be discarded.

For a figure, use **Copy** in the image window;
Cmd+C/Ctrl+C in a graph/image window copies a figure with axes. For dataset
interchange select the item and choose **File > Export > Image/stack...**; for curves
choose **File > Export > Profile as TXT...**. Rendered figures reflect contrast and
annotations. Choose numerical TIFF output when you need image values rather
than the displayed colours. More: :doc:`how_to_display_export`.

Keep notes with the dataset and use **Utilities > Notebooks > New notebook...**
for experiment-wide interpretation; save the note/notebook and then the
experiment. **Window > Spaces** (or the layout icon at the bottom of the Data
Browser) groups windows into named Spaces. **Edit > Preferences...**
(on macOS, the application Preferences menu) sets display, processing, and
workspace defaults. Use **Window > Background Tasks** to inspect running work.

For spectroscopy references, open **Utilities > References > XPS periodic
table...**, select elements, and set BE/KE, photon energy, and work function.
For automation, **Utilities > Scripting** provides a Python console and optional
Jupyter kernel connected to the experiment. See :doc:`xps_reference` and
:doc:`scripting` for details.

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
