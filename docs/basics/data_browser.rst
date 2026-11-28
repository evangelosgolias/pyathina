Data Browser
============

Your experiment: datasets, profiles and folders. Everything you load or create
appears here, and is saved with **File > Save Experiment**.

.. figure:: ../_static/manual/data-browser.png
   :alt: The Data Browser with two folders and the Inspector tab open.
   :width: 560px

   **The Data Browser** is pyAthina's main window.

1. **Current folder** (blue dot) — new data lands here.
2. **Datasets and folders** — select to inspect, double-click to display,
   drag to reorganise. **Size** is each dataset's size (13 MB, 300 MB,
   1.2 GB); hover it to see the memory including the original copy.
3. **Details** — **Preview**, **Inspector** (axes, units, metadata) and
   **History** of the selected item.
4. **Folder** and **Actions** menus — see below.
5. **Import**, then the **Python console**, **Spaces** and
   **keyboard shortcuts** icons.

Everyday actions
----------------

.. list-table::
   :header-rows: 1
   :widths: 40 35 25

   * - To…
     - Do this
     - Key
   * - Display a dataset
     - Double-click it, or **Display**
     - ↵
   * - Rename
     - Slow double-click, or **Folder > Rename**
     - ⌘R
   * - Make a folder
     - **Folder > New data folder**
     - ⇧⌘N
   * - Choose where new data goes
     - Select a folder, **Folder > Set current folder**
     - ⌘F
   * - Move items
     - Drag them onto a folder (**Edit > Undo last move**: ⌘Z)
     -
   * - Duplicate
     - Select a dataset
     - ⌘D
   * - Combine images into a stack
     - **Actions > Make stack**
     - ⇧⌘M
   * - Show all metadata and a note
     - **Actions > Show metadata**
     - ⌘I
   * - Calibrate axes
     - **Actions > Set dataset scaling**
     -
   * - Remove
     - **Actions > Remove**
     - ⌘⌫
   * - Show or hide Details
     - **Details**
     - Space
   * - Find by name
     - Filter
     - ⇧⌘F

.. _cleanup-experiment:

Cleanup experiment
------------------

Find and delete the datasets that take the most memory and disk space.

.. figure:: ../_static/manual/cleanup.png
   :alt: The Cleanup experiment list with two of three datasets ticked.
   :width: 560px

   **Window > Cleanup experiment...**

1. **The list** — every dataset using more memory than you entered, largest
   first, **all ticked**. Untick the ones to keep. **Displayed** marks
   datasets shown in a window.
2. **Force delete displayed datasets** — off by default: displayed datasets
   are skipped and kept. Tick it to close their windows and delete them too.
3. **Proceed** — asks once more (“Are you sure…”) before deleting.

Steps: **Window > Cleanup experiment...**, type a size in MB (for example
``100``), untick what you want to keep, **Proceed**, confirm. The status bar
reports what was deleted, how much was freed and which displayed datasets
were kept.

**Memory** is what deleting frees: the dataset plus its separate original
copy when it has one (so it can be twice the **Size** shown in the Data
Browser). Deleting works like **Actions > Remove**: it becomes
permanent when you save the experiment. Before that, **File > Revert
Changes...** brings everything back (for an experiment saved before).

Good to know
------------

* **Sort by** name, acquisition time, date added, type, frame count,
  dimensions, size or insertion order; **Asc / Desc** flips the order
  (Size + Desc puts the largest first).
* **Save** often: **File > Save Experiment** keeps datasets, profiles,
  metadata, notes, Spaces and window layout in one ``.h5`` file. Autosave
  can keep a recovery copy: :doc:`saving`.
* **Remove** only affects the open experiment until you save.

See also: :doc:`metadata` · :doc:`importing` · :doc:`spaces`
