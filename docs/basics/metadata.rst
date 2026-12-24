Metadata and notes
==================

athina keeps everything about a dataset with it: axes and units, source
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
   Saving the experiment also stores a note you typed and did not save yet,
   as it does the text of an open notebook.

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
     - Experiment-wide notes: **Utilities > Notebooks > New notebook...**. They stand
       in **UserData**, below.

.. _user-data:

UserData
--------

What you write yourself is in one place, the folder **UserData** at the top of the Data
Browser: your notebooks, the pages of :ref:`View > New Figure <figure-page>`, and the notes
you typed in the :ref:`scan list <scan-list>`. It appears with the first of them, and it is
saved with the experiment. The scan notes there are a copy, one row for each data folder:
``ScanNotes.csv`` beside your data is the original, and the copy follows it.
Double-click a row to open it, right-click it to rename or remove it. (The scan notes
have the name of their data folder.)

.. figure:: ../_static/manual/user-data.png
   :alt: UserData at the top of the Data Browser, with a figure and a notebook
   :width: 60%

   UserData (1) with a figure and a notebook

It cannot be lost by accident. athina asks before it removes a row. To remove the whole
folder, select it, choose **Actions > Remove** and type its name: the window says what
would be lost. The console and your macros cannot remove it, and it is no place for datasets.

.. _folder-notes:

Folder notes
------------

A folder can have a note too: the sample, the conditions, what you
concluded from its data.

1. Right-click the folder in the Data Browser > **Folder note…**, or select
   it and choose **Show metadata** (⌘I). Every folder has one, root too.
2. Write, then press **Save note**. Save the experiment to keep it.

The note shows when you hover over the folder, in **Details** and in the
**Inspector** tab. It stays with the folder when you rename or move it,
and comes along when you drag the folder in from another experiment
(**Browse…**). In the console, ``Note root:'Sample A':, "annealed"``
adds a line to a folder's note; a path ending in ``:`` is a folder
(:doc:`../console_guide`).

Good to know
------------

* **Missing calibration?** Axes then show pixels and layer numbers. Fix it
  with **Actions > Set dataset scaling**.
* **ROI stats** in the image marquee menu reports region statistics
  (:doc:`image_window`).
* Metadata, notes (dataset and folder) and history are saved inside the
  experiment ``.h5``.

See also: :doc:`data_browser` · :doc:`../data_model` · :doc:`../provenance`
