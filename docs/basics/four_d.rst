4D data
=======

A 4D dataset is a series of stacks: one stack of layers (``z``, for example
energy) for every value of a fourth parameter ``t``, such as time,
temperature or field. Each stack is a **chunk**, as Igor Pro calls its fourth
dimension.

.. figure:: ../_static/manual/4d-image-window.png
   :alt: An image window of 4D data with a chunk slider above the layer slider.
   :width: 100%

   Chunk 3 (t = 1.5 s), layer 19 (779.5 eV) of a 4D dataset.

1. **Chunk** — drag the slider, type a chunk number, or press ↑/↓ (⇧ for
   10). The layer stays the same, so one energy can be followed in time.
2. The chunk's t value, here 1.5 s (nothing for plain chunk numbers).
3. **All chunks** — off: operations work on the chunk shown; on: on every
   chunk (below).
4. **Layer** — the layer slider, as for any stack (←/→).

Contrast, the marquee, ROIs, profiles and measurements work as for any stack,
on the chunk shown. The z profile, line and plane profiles follow when you
change the chunk.

Getting 4D data
---------------

* **Files.** HDF5 datasets with four dimensions ``(t, z, y, x)``, NumPy
  ``.npy`` arrays, TIFF hyperstacks with time frames (ImageJ ``TZYX``) and Igor
  waves with chunks open as 4D data (:doc:`importing`).
* **Stacks you already have.** Select two or more stacks of one size in the
  :doc:`data_browser`, right-click and choose **Combine into 4D…** (or press
  **Combine stacks → 4D** in the 4D data processing panel, below). Give a
  name and the chunk axis: label, units, first value and step. The stacks
  become chunks in the order you selected them (⌘-click one by one; a Shift
  range of three or more, or ⌘A, gives the list's order). They need the same
  axis units (layers without z values, only numbered, go with any) and take
  the first stack's axes; the status bar says when those of another stack differ
  (by more than a thousandth of a step). A stack whose
  energies run in the opposite direction to the first one's is turned round,
  so that a layer is one energy in every chunk.
* **The console.** ``Make/N=(rows, columns, layers, chunks)`` or
  ``Concatenate {stack1, stack2}, ts`` in Igor mode, ``Make("ts", (t, z, y,
  x))`` in Python mode (:doc:`../scripting`).

Calibrate the chunk axis later with **Actions > Set dataset scaling**: 4D data
have a ``T axis`` row there.

One chunk or all chunks
-----------------------

Every stack tool works on 4D data:

* With **All chunks** off, an operation changes (or copies) only the chunk
  shown.
* With **All chunks** on, it runs on every chunk, with a progress window that
  can cancel. Filters, background removal, flattening, thresholds, edges,
  normalising, binning, resampling, XMCD and drift correction all do so.
  **Extract to folder** makes an image of each layer you name of every chunk
  (``<name>_t001_extract_4``).
  Drift correction corrects one chunk after the other; **Apply saved** and
  manual drift move the layers of every chunk alike.
* A second dataset (the reference of **Normalise by image** or **by stack**,
  w1 or w2 of **XMC(L)D** and **Calculate**) gives each chunk its chunk of
  the same number, if it is 4D with as many chunks. Otherwise the chunk it
  shows, or all of a 3D dataset, serves every chunk. So do the angle map and the
  weight of an **Arrow map** and the two maps of a **Domain Polar Plot** for the
  chunk shown.
* What all chunks share is changed in every chunk, whatever the switch says:
  **Remove**, **Flip stack**, **Rotate axes**, **Rotate by FoVRot** and
  **Overwrite** in **Rotate image…**. Rotate by FoVRot refuses chunks that
  differ in FoVRot: split them into stacks first.
* Interactive windows (FFT filtering, PCA, particle analysis, interactive
  XMCD, XMLD fits, domain segmentation) and **Edit data** work on the chunk
  shown.

The dataset's history (:doc:`metadata`) records which chunks each operation
used.

4D data processing panel
------------------------

.. figure:: ../_static/manual/4d-panel.png
   :alt: The 4D data processing panel with its four groups of buttons.
   :width: 380px

   The 4D data processing panel, for chunk 3 (t = 1.5 s) of a 4D dataset.

**Window > Panels > 4D Data Processing** opens the panel with the operations on
the chunk axis. They act on the 4D dataset in the front image window; the
**Target** line shows it and the chunk shown. Other operations live in the
usual panels and work on the chunk shown, or on every chunk with **All
chunks**.

**Extract chunk**
   Copies chunks into a new dataset: one chunk gives an ordinary stack
   (``<name>_chunk3``), several a 4D dataset (``<name>_chunks``).

**Split to folder**
   Every chunk as its own stack (``<name>_t000``, ``<name>_t001``, …) in a
   new folder.

**Remove chunks**
   Removes chunks from the dataset; a backup is kept.

**Swap z ↔ t**
   Exchanges layers and chunks: layer *k* of chunk *n* becomes layer *n* of
   chunk *k*, axes included. With one layer per chunk, for example after
   **Average stack** of every chunk, the result is an ordinary stack along t.
   Marks drawn on one layer go, as no layer holds their images any more; the
   backup keeps them.

**Average chunks**, **Sum chunks**
   The mean or sum of all chunks, point by point, as a new stack
   (``<name>_tavg``, ``<name>_tsum``). The sum of maps of angles is no angle:
   it has no unit, and later steps take its values as plain numbers.

**t profile**
   The mean (or sum) of the selected region on the layer shown, for every
   chunk (below). **Data > 4D Data > t Profile** and **t–z Map** do
   the same. The region takes its pixels as a Z profile does; pixels
   without a value (NaN) are left out, and a chunk with none in the region
   gives NaN.

**t–z map**
   The mean (or sum) of the selected region for every layer and chunk, as one
   image: x is z (energy), y is t (``<name>_tz``). NaN pixels are left out as
   in the t profile. Where t turns back (a field run up and down again), it
   cannot be the axis of an image: y then counts the chunks, the status bar
   says so, and the values of t stay in the history. The same goes for z.

**Combine stacks → 4D**
   Joins the stacks selected in the Data Browser, as **Combine into 4D…**
   above.

.. _t-profile:

t profile
---------

.. figure:: ../_static/manual/4d-t-profile.png
   :alt: A t profile: the mean of a region for every chunk.
   :width: 100%

   The mean of the ROI on layer 19 (779.5 eV) for every chunk.

The z profile's counterpart along t. Draw a region as for a
:doc:`z profile <z_profile>` and press **t profile** in the 4D data
processing panel. The curve follows when
you move the region or change the layer; the dashed line marks the chunk
shown, and dragging it changes the chunk. **Mean** or **sum** is the z
profile's choice in the **Profilers** panel. **Save** keeps the curve in
the Data Browser (``<name>_tprof``).

Saving and large files
----------------------

* Projects keep 4D data and the chunk shown. A project with 4D data needs
  athina 1.3 or later; projects without stay readable by earlier versions.
* **Export > TIFF** of the whole dataset writes all chunks (axes ``TZYX``,
  read back as 4D by athina and tifffile); one image comes from the chunk
  shown, and so does a PDF, GIF or WebP file. The dialog and the status bar
  say so.
* 4D data of 1 GB or more are not loaded into memory: from HDF5, NumPy,
  TIFF and Igor files, and from a saved experiment when it is opened again.
  athina copies them once, a chunk at a time, into a temporary file on the
  local disk (which needs that much free space) and reads the parts in use
  from there; the temporary file is deleted when no longer needed. The
  original file is never read in place, so files on network or cloud drives
  are safe.
* Results of processing are in memory. Changing one chunk of a large dataset
  copies the whole dataset once, so that undo, the backup and the original
  stay as they were; drift correction checks first that there is memory for
  that.
* A 4D TIFF file needs a time axis (ImageJ ``TZYX``); other four-dimensional
  TIFF files (with channels, say) are not opened.
