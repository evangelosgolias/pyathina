Metadata and notes
==================

pyAthina keeps everything about a dataset with it: axes and units, source
file, acquisition values, processing history and your notes.

.. figure:: ../_static/manual/metadata.png
   :alt: The metadata window with a dataset note.
   :width: 560px

   **Actions > Show metadata** (⌘I) in the Data Browser.

1. **Everything recorded** — axes, units, source file, acquisition values and
   processing history, as a table of fields and values; nested entries fold
   out. Type in **Search metadata…** to find an entry. Times stored in UTC
   show in your local time. ⌘C or a right-click copies a value exactly as
   stored, or **Copy all metadata**.
2. **Dataset note** — your observations; they travel with the dataset.
3. **Save note** — stores the note. Save the experiment to keep it.

Where to look
-------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Place
     - Shows
   * - **Inspector** tab
     - A quick look at the selected item: the same searchable table. Open
       **Details** (Space) in the :doc:`data_browser`.
   * - **History** tab
     - Every operation that produced the dataset, with its parameters
       (:doc:`../provenance`).
   * - **Show metadata** (⌘I)
     - Everything, plus the editable **Dataset note**.
   * - **Notebooks**
     - Experiment-wide notes: **Utilities > Notebooks > New notebook...**

Good to know
------------

* **Missing calibration?** Axes then show pixels and layer numbers. Fix it
  with **Actions > Set dataset scaling**.
* **ROI stats** in the image marquee menu reports region statistics
  (:doc:`image_window`).
* Metadata, notes and history are saved inside the experiment ``.h5``.

See also: :doc:`data_browser` · :doc:`../data_model` · :doc:`../provenance`
