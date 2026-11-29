Importing data
==============

Bring files from disk into your experiment.

.. figure:: ../_static/manual/import.png
   :alt: The Import window with three files selected.
   :width: 560px

   **Import** — open it with the **Import** button in the Data Browser or
   **Operations > Import...**

1. **Set root...** — the disk folder to browse. Your experiment is not
   affected.
2. **Files** — click one; Shift- or ⌘-click several. **Kind** names the
   format, and **Size** matches the Data Browser.
3. **Load** — every selected file becomes its own dataset.
4. **Load as stack** — compatible files become the layers of one stack.
5. **Browse…** — select an experiment file (``.h5``, ``.h5xp``, ``.ptyr``,
   ``.ibw``) to open it in a separate browser, then drag datasets or folders
   into your Data Browser.

Steps
-----

1. In the Data Browser, set the **current folder** (blue dot): new datasets
   land there. See :doc:`data_browser`.
2. Open **Import** and choose **Set root...**.
3. Select files and press **Load** or **Load as stack**.

Drag and drop
-------------

Drag files or folders from Finder (or your file manager) onto the Data
Browser. The files are copied into the experiment; nothing is moved.

* Drop on a folder to import there; anywhere else, into the current folder.
* One file is imported right away. Several files, or a folder, ask:
  **Import as separate datasets** or **Import as one stack**.
* A pyAthina experiment asks: **Open this experiment** or **Browse its
  datasets…**. Igor experiments (``.h5xp``) open in a browser.

Good to know
------------

* **Formats:** TIFF, Elmitec DAT, NumPy NPY, HDF5, Igor IBW. Details in
  :doc:`../file_formats`.
* **Selected folders** contribute their DAT files.
* **Load ID…** finds files named ``*-ID-*`` in the root folder and builds one
  ``wID`` stack.
* **HDF5:** with an active :doc:`HDF5 import profile <hdf5_profiles>`,
  **Load** and **Load as stack** read your files with it. Without one,
  **Load** imports every image in the file and **Load as stack** asks for a
  profile.
* **Whole HDF5 hierarchy:** **File > Full HDF5 import...**
* **Igor experiments:** **File > Open Igor Pro .h5xp...**
* **Already loaded images:** select them and **Actions > Make stack** (⇧⌘M).
* **Importing ≠ opening.** **File > Open Experiment...** replaces your
  experiment; importing adds to it.

See also: :doc:`hdf5_profiles` · :doc:`data_browser` · :doc:`metadata`
