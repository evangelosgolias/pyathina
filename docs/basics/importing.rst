Importing data
==============

Bring files from disk into your experiment. While you measure,
:doc:`the scan list <../scan_list>` (**File > Scan List…**) is the shorter way: it
shows the scans in your data folder as they come, and imports one with a
click.

.. figure:: ../_static/manual/import.png
   :alt: The Import window with three files selected.
   :width: 560px

   **Import** — open it with the **Import** button in the Data Browser or
   **File > Import > Import Window…** (⇧⌘I).

1. **Set root** — the disk folder to browse. Select a folder in the list and
   press **Set root** to open it; with no folder selected, it asks for one.
   ‹ and › go back and forward, **Up** to the parent folder. Your experiment
   is not affected.
2. **Files** — click one; Shift- or ⌘-click several. **Kind** names the
   format, and **Size** matches the Data Browser. Files athina cannot import
   (documents, JSON…) are greyed: you see them, but they do not load. The
   **note** under the list says what athina makes of the selected file and
   how it opens; pointing at a greyed file says why it is greyed (an STXM
   scan's ``.xim`` images: load its ``.hdr``). **All formats** opens the
   table of supported files (:doc:`../file_formats`).
3. **Load files by name** — type a filename pattern and press **Load
   matching** (or Return): the image files in the root folder whose names
   match become one stack, sorted by file name. ``*`` is any text, ``?`` one
   character; a pattern without them matches names that contain it, and
   case does not matter. **Subfolders** searches the folders below too. An
   athina experiment whose name matches is left out: it is no image. The
   stack is named after the pattern (``*-0042-*`` gives ``w0042``).
4. **Load** — every selected file becomes its own dataset. One that cannot be
   read (still being written, say) is named in the status bar, and the others
   load.
5. **Load as stack** — compatible files become the layers of one stack, or
   none does: a file that cannot be read is named.
6. **Browse…** — select an experiment file (an athina or HDF5 file,
   NeXus ``.nxs``, PtyPy ``.ptyr``, or Igor's ``.ibw``, ``.h5xp`` and
   ``.pxp``) to open it in a separate browser, then drag datasets or folders
   into your Data Browser. **Load** or a double-click on an experiment
   (athina's, or Igor's ``.h5xp`` and ``.pxp``) browses it too.

Steps
-----

1. In the Data Browser, set the **current folder** (blue dot): new datasets
   land there. See :doc:`data_browser`.
2. Open **Import** and go to your data folder with **Set root**.
3. Select files and press **Load** or **Load as stack**.

Drag and drop
-------------

Drag files or folders from Finder (or your file manager) onto the Data
Browser. The files are copied into the experiment; nothing is moved.

* Drop on a folder to import there; anywhere else, into the current folder.
* One file is imported right away. Several files, or a folder, ask:
  **Import as separate datasets** or **Import as one stack**.
* An athina experiment asks: **Open this experiment** or **Browse its
  datasets…**. Igor experiments (``.h5xp``, ``.pxp``) open in a browser.

Good to know
------------

* **Formats:** TIFF, PNG, JPEG, GIF, Elmitec DAT, NumPy NPY, HDF5, NeXus,
  Igor IBW, Igor experiments (H5XP, PXP), and spectra in text files.
  Details in :doc:`../file_formats`.
* **Spectra in text files** (``.txt``, ``.csv``, ``.xmu``…): **Load** or
  drop them. The first column is x and each other column becomes a 1D
  dataset of its own, ready for the graph, peak fitting and sum rules
  (:doc:`../file_formats`).
* **Stacks in one file:** a multi-page TIFF or an animated GIF loads as one
  stack, a layer per page or frame. **Load as stack** joins several such
  files, or single pictures, into one stack.
* **Color pictures** become gray (luminance); see
  :doc:`../file_formats`.
* **Igor experiments (.pxp, .h5xp):** the browser shows their data folders,
  with 1D waves as profiles. Text and empty waves are left out; the status
  bar says how many. Click a column's title to sort by name, shape, size or
  type; folders stay on top. To take data without dragging, select rows and
  press **Return**, double-click a dataset, or press **Copy to Current
  Folder**: they go to the Data Browser's current folder. The line at the
  bottom filters by name.
* **Selected folders** contribute their DAT files.
* **Load ID…** finds files named ``*-ID-*`` or ``*-ID.*`` (such as
  ``scan-0123.h5``) in the root folder and builds one ``wID`` stack. **File > Scan List…** lists the ScanIDs in a folder and all
  folders in it (:doc:`../scan_list`). For any other part of a name, use **Load files by name**
  (Igor athina's "Filename pattern matching to stack"); the stack's
  metadata keeps the pattern and the folder searched.
* **HDF5:** with an active :doc:`HDF5 import profile <hdf5_profiles>`,
  **Load** and **Load as stack** read your files with it. Without one,
  **Load** imports every image in the file and **Load as stack** asks for a
  profile.
* **NeXus:** **Load** needs no profile. It takes the images and spectra that the
  file calls its data, with axes, units and photon energy; **Browse…** shows
  the other arrays too (:ref:`nexus-files`).
* **Whole HDF5 hierarchy:** **File > Import > All Datasets of HDF5 Files…**
* **Igor experiments:** **File > Open Experiment…** opens one (``.h5xp`` or
  ``.pxp``) as your experiment; **Browse…** shows it beside yours, to drag
  datasets from.
* **Columns of a text or JSON file** that **Load** does not read as you want:
  **File > Import > Table…**, where you say which column is x (:ref:`import-table`).
* **Every way in, in one menu:** **File > Import** (Import Window…, Browse
  Experiment…, Table…, the HDF5 entries and **Supported Files…**, the table of what
  athina reads: :doc:`../file_formats`).
* **Already loaded images:** select them and **Actions > Make stack** (⇧⌘M).
* **Importing ≠ opening.** **File > Open Experiment…** replaces your
  experiment; importing adds to it.

.. _cloud-files:

Files in OneDrive, iCloud Drive and other cloud drives
------------------------------------------------------

A cloud drive can keep a file *online only*: its name, size and date are on
your computer, its contents are not, and the first read downloads it.

* **Listing never downloads.** The Import list shows such folders without
  reading any file.
* **Loading downloads first, in the background.** The status bar says
  **Downloading … from OneDrive** and **Background tasks** follows it;
  athina stays usable, and the data appear when the download is done, in the
  folder they were loaded for: the one they were dropped on, or the one that
  was the current folder then. This covers double-click, **Load**, **Load as stack**, **Load ID…**,
  **Load files by name**, **Browse…**, drag and drop, and the **File**
  menu's loaders.
* **Opening an experiment** that is online only shows a progress window
  with **Cancel**.
* **To have a folder ready at once**, choose **Always Keep on This Device**
  for it in Finder (Windows: **Always keep on this device** in Explorer).

See also: :doc:`../scan_list` · :doc:`hdf5_profiles` · :doc:`data_browser` · :doc:`metadata`
