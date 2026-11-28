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
   drag to reorganise.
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

Good to know
------------

* **Sort by** name, acquisition time, date added, type, frame count,
  dimensions or insertion order; **Asc / Desc** flips the order.
* **Save** often: **File > Save Experiment** keeps datasets, profiles,
  metadata, notes, Spaces and window layout in one ``.h5`` file.
* **Remove** only affects the open experiment until you save.

See also: :doc:`metadata` · :doc:`importing` · :doc:`spaces`
