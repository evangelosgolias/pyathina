Custom HDF5 files
=================

Every beamline writes HDF5 differently. An **import profile** tells pyAthina
where the images, axes and metadata are. Make it once, reuse it for every
file.

.. figure:: ../_static/manual/hdf5-profile.png
   :alt: The HDF import profile dialog after opening a sample file.
   :width: 100%

   **File > Set HDF Import Profile...**

1. **Open HDF5 file…** — pick one of your files. pyAthina guesses the image
   data, the axes and the metadata.
2. **File structure** — browse the groups and datasets to check the guess.
3. **Data path** — the 2D/3D image dataset. Every field stays editable.
4. **Metadata mapping** — scalars and short texts to keep, with your names and
   units (**Add row** / **Remove row**).
5. **Set active** — Import now uses this profile for HDF5 files.

Steps
-----

1. **File > Set HDF Import Profile...** and **Open HDF5 file…**.
2. Check **Data path** and the **Z / Y / X axis** paths, labels and units.
   The **Preview** updates as you type and reports missing paths.
3. Give it a **Profile name**, press **Save profile**, then **Set active**.
4. Import files as usual (:doc:`importing`).

Good to know
------------

* **Active profile** is shown at the top left; **Clear active** turns it off.
* **Preset** switches between saved profiles; **Delete profile** removes one
  (after asking).
* **Load profile…** reads a profile shared as a JSON file.
* Profiles live in pyAthina's preferences, so they work in every experiment.

See also: :doc:`importing` · :doc:`../file_formats`
