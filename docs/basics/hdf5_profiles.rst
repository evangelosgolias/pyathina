Custom HDF5 files
=================

Every beamline writes HDF5 differently. An **import profile** tells athina
where the images, axes and metadata are. Make it once, reuse it for every
file.

.. figure:: ../_static/manual/hdf5-profile.png
   :alt: The HDF import profile dialog after opening a sample file.
   :width: 100%

   **File > Import > HDF5 Import Profile…**

1. **Open HDF5 file…** — pick one of your files. athina guesses the image
   data, the axes and the metadata.
2. **File structure** — browse the groups and datasets to check the guess.
3. **Data path** — the 2D, 3D or 4D image dataset. Every field stays editable.
4. **Metadata mapping** — scalars and short texts to keep, with your names and
   units (**Add row** / **Remove row**).
5. **Set active** — Import now uses this profile for HDF5 files.

Steps
-----

1. **File > Import > HDF5 Import Profile…** and **Open HDF5 file…**.
2. Check **Data path** and the **Z / Y / X axis** paths, labels and units
   (**T axis** is for 4D data). The **Preview** updates as you type and
   reports missing paths.
3. Give it a **Profile name** and press **Set active**: the profile is saved
   as the form shows it, and Import uses it. (**Save profile** saves it only.)
   athina asks before a profile guessed from a file replaces a saved one of
   that name.
4. Import files as usual (:doc:`importing`).

Good to know
------------

* **Active profile** is shown at the top left; **Clear active** turns it off.
* **Preset** switches between saved profiles; **Delete profile** removes one
  (after asking).
* **Load profile…** reads a profile shared as a JSON file.
* **Axes that do not fit:** of more values than layers, as a scan that was
  stopped leaves them, the first are taken. When the path is not in the file,
  or gives fewer values, the layers are numbered (units ``index``) and the
  status bar says so.
* **NeXus files** that name their axes need no profile (:ref:`nexus-files`). Of others
  the status bar says which axes athina numbered: choose their lists here. When a
  file names an axis that a profile cannot give, such as the edges of the energy
  steps or numbers with a factor of their own, the guess leaves it empty and the
  **Preview** says why.
* **Units left empty** are taken from the file, where it gives them with the
  values. When it gives none, the axis has no unit. ``px`` and ``index`` are for axes without
  a path, which are numbered.
* **Metadata** are numbers, texts and lists. A dataset of more than 100,000
  values (the images, put into the table by a double-click in the file's
  structure) is left out, and the **Preview** says so.
* Profiles live in athina's preferences, so they work in every experiment.

See also: :doc:`importing` · :doc:`../file_formats`
