Data Browser
============

Your experiment: datasets, profiles and folders. Everything you load or create
appears here, and is saved with **File > Save Experiment**.

.. figure:: ../_static/manual/data-browser.png
   :alt: The Data Browser with two folders and the Inspector tab open.
   :width: 560px

   **The Data Browser** is athina's main window.

1. **Current folder** (blue dot) — new data lands here.
2. **Buttons** — **Display**, the **Folder** and **Actions** menus,
   **Details**, **Import**, then the **Python console**, **Spaces** and
   **keyboard shortcuts** icons.
3. **Datasets and folders** — select to inspect, double-click to display,
   drag to reorganise. Drag files from Finder here to import them
   (:doc:`importing`). While the experiment is empty, the list says so
   and offers **Open Experiment…** (⌘O), **Import…** (⇧⌘I) and **Recent**
   (the experiments you opened lately). **Size** is each dataset's size (13 MB, 300 MB,
   1.2 GB); hover it to see the memory including the original copy. A
   folder's **Size** is the memory of all it holds, original copies
   included (the top folder's: the whole experiment); hover it to see how
   much of it is original copies and backups. Notebooks, figure pages and
   scan notes stand at the top, in **UserData** (:ref:`user-data`).
4. **Column titles** — click to sort; right-click to choose the columns
   and the sort order.
5. **Details** — **Preview**, **Inspector** (axes, units, metadata) and
   **History** of the selected item. The slider under the preview of a stack, or
   the mouse wheel over the picture, goes through its layers; beside it stand the
   number of the layer, counted as in the image window, and its value
   (``1/3   284.5 eV``). This is only for looking: no window and no data change.

.. _close-data-browser:

Close it, and open it again
---------------------------

On a Mac the Data Browser closes like any other window: its red button and
**⌘W** only hide it. Your images, graphs and the experiment stay open, and
athina asks nothing, for nothing is lost.

* **Window > Data Browser** (**⌘B**) opens it again, from any window of
  athina, and brings it to the front when other windows cover it.
* With no window of athina open, a click on athina in the Dock opens it too.
  So do **New Experiment**, **Open Experiment…** and an image's **Show source
  data**.
* While it is closed, the image or saved profile in front counts as the dataset
  selected in it: **File > Export**, the **Slice Viewer** and the like are
  for that one. Open again, the list has the selection you left.
* What its status bar says shows for a few seconds at the lower edge of the
  window in front.
* **⌘Q** ends athina, and asks first whether to save. Started from a terminal,
  ``pyathina`` runs until then.

athina always starts with the Data Browser open. On Windows and Linux the menus
are part of the Data Browser: closing it ends athina there, and **Ctrl+B**
brings it to the front.

Everyday actions
----------------

.. list-table::
   :header-rows: 1
   :widths: 40 35 25

   * - To…
     - Do this
     - Key
   * - Display a dataset, or all those selected
     - Double-click one; **Display** (button or right-click) for all: each
       image in its window, 1D datasets in one graph
     - ↵
   * - Rename
     - Slow double-click, or **Folder > Rename**. A backup
       (``<name>_undo``) is renamed along with its dataset
     - ⌘R
   * - Make a folder
     - **Folder > New data folder**
     - ⇧⌘N
   * - Choose where new data goes
     - Select a folder, **Folder > Set current folder**
     - ⌘F
   * - Move items
     - Drag them onto a folder, onto a dataset in it, or onto the empty
       area below the list for root (**Edit > Undo Move**: ⌘Z)
     -
   * - Use a dataset in a tool
     - Drag it onto the tool's list: w1 or w2 of the sum rules, a map of
       the RGB composite, **Only where** of the angle histogram, the
       profile overview, STXM's I₀ dataset. Several datasets fill the
       lists in order (w1 then w2; red, green, blue); the lists they would
       fill light up while you drag
     -
   * - Duplicate
     - Select one dataset or several (right-click > **Make a copy**, or
       **Make 3 copies**); the copies are selected after. Backups are left
       out
     - ⌘D
   * - Combine images into a stack
     - **Actions > Make stack**. The layers come in the order you ⌘-clicked
       the images; a Shift range of three or more, or ⌘A, gives the list's
       order (of two, the one clicked first stays first)
     - ⇧⌘M
   * - Combine images into a stack for a look
     - Right-click > **Make transient stack**: ``ath_tr_stack``, which goes,
       with its backup, when its last window closes, also after processing
       such as drift correction; its Edit data and Slice viewer windows
       close with it (values typed and not applied are asked about first).
       Rename it, or make a copy, to keep it. Saved with the experiment, it
       is an ordinary dataset when you open that again, and stays
     -
   * - Combine stacks into 4D data
     - Right-click > **Combine into 4D…** (:doc:`four_d`)
     -
   * - See a stack along its rows, columns and layers
     - Select it, right-click > **Slice viewer** (:doc:`slice_viewer`)
     -
   * - See three maps together, and where they overlap
     - Select one to three maps, right-click > **RGB composite…**
       (:doc:`../how_to_rgb_composite`)
     -
   * - Show all metadata and a note
     - **Actions > Show metadata**
     - ⌘I
   * - Write a folder note
     - Right-click a folder > **Folder note…**, or select it and press ⌘I
       (:ref:`folder notes <folder-notes>`)
     - ⌘I
   * - Calibrate axes
     - Right-click > **Change Scaling…**, also for several datasets at once
       (:ref:`more <change-scaling>`)
     -
   * - Look at or change values
     - Right-click > **Edit data...** (:ref:`below <edit-data>`)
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
   * - Find the dataset of an image
     - Right-click the image > **Show source data**: the Data Browser comes
       to the front with the dataset selected, its folders opened (a
       filter that hides it is cleared)
     -

.. _edit-data:

Edit data
---------

See and change the numbers of a dataset in a table.

.. figure:: ../_static/manual/data-editor.png
   :alt: The Edit data table showing layer 8 of 20, with one changed value.
   :width: 560px

   Right-click a dataset > **Edit data...**

1. **Layers** — an image shows one layer at a time: **◀ / ▶**, or type a
   layer number. Layers count from 0, so a stack of 21 layers reads
   **0/20** to **20/20**. The z value of the layer is shown next to it.
2. **Values** — rows are y, columns are x; each title shows the index and,
   in brackets, the calibrated position. Double-click a cell and type a
   number, or ``NaN``: the cell shows the exact stored value, and leaving
   it unchanged changes nothing. A number too large or too small to be stored
   (``1e400``) is not taken, and the line at the bottom says so. Changed cells are **bold**. Profiles show
   one column of values.
3. **Apply** writes the changes to the dataset (⌘↵, also while you are
   still typing in a cell), with an entry in **History**; open windows
   update. **Revert** discards the changes not applied yet.

Good to know: whole-number data (for example ``uint16`` counts) become
floating point if you type a fraction, a negative or too large a number, so
nothing is cut off (the header then shows ``uint16 → float64``). Above 2⁵³
(9 × 10¹⁵) ``float64`` does not have every whole number: athina asks before other
values change by some counts. Only the
changed cells are kept until you apply, so large stacks open quickly.
Closing the table, quitting or opening another experiment with unapplied
changes asks first; removing the dataset closes its table. If another tool
changes the dataset while the table is open, the table shows the new values,
of another size too (binned, cropped). Values typed and not applied keep the
old ones in the table: **Apply** then asks before overwriting, and refuses
when the size changed; **Revert** shows the new data.

Of 4D data the table holds the chunk shown, named in its title. **Edit
data...** on another chunk opens that one, and asks first about values typed
and not applied. After chunks were removed, or swapped with the layers,
**Apply** refuses values typed before: they may belong to another chunk. So
it does when the x, y or z values changed since (the stack was flipped, or
given another scale): they may belong to another place.

.. _cleanup-experiment:

Cleanup experiment
------------------

Find and delete the datasets that take the most memory and disk space.

.. figure:: ../_static/manual/cleanup.png
   :alt: The Cleanup experiment list with two of three datasets ticked.
   :width: 560px

   **File > Clean Up Experiment…**

1. **The list** — every dataset using more memory than you entered, largest
   first, **all ticked**. Untick the ones to keep. **Displayed** marks
   datasets shown in a window or on an open figure page, or whose backup is.
2. **Force delete displayed datasets** — off by default: displayed datasets
   are skipped and kept. Tick it to close their windows and delete them too.
3. **Proceed** — asks once more (“Are you sure…”) before deleting.

Steps: **File > Clean Up Experiment…**, type a size in MB (for example
``100``), untick what you want to keep, **Proceed**, confirm. The status bar
reports what was deleted, how much was freed and which displayed datasets
were kept.

**Memory** is what deleting frees: the dataset plus its separate original
copy when it has one (so it can be twice the **Size** shown in the Data
Browser). A backup often shares its values with that original copy:
sums (of a folder, of the list, of what was freed) count them once. Deleting works like **Actions > Remove**: a dataset's backup
goes with it (the question and the status bar count the backups), and it
becomes permanent when you save the experiment. Before that, **File > Revert
Changes...** brings everything back (for an experiment saved before).

Good to know
------------

.. image:: ../_static/manual/browser-header-menu.png
   :alt: The menu on the column titles: columns to show and sort orders.
   :align: right
   :width: 190px

* **Choose the columns:** right-click the column titles (Name, Shape, …) and
  under **Show columns** tick the ones to show: **Shape**, **Size**, **Type**, **Created** (when the
  dataset was added to the experiment) and **Modified** (last change of its
  data or metadata; viewing it is not a change). **Name** always shows;
  Created and Modified are off at first. Your choice is remembered.
* **Sort:** click a column title (Name, Shape, Size, Type, Created,
  Modified) to sort by it; click it again to flip the order (the arrow in the
  title shows which way). For example, click **Size** twice for the largest
  first. The same right-click menu lists every order under **Sort by**,
  including acquisition time, frame count and insertion order (no column of
  their own): the current order is ticked with ▲/▼, choosing it again flips
  it, and **Descending** sets the direction.
* **One name in two folders:** scans kept in a folder each can hold
  datasets of the same names. Where a list to choose from has a name twice
  (w1 and w2 of XMC(L)D and the sum rules, I₀, the RGB composite, the
  **Window** menu…), it shows the folder too: ``cp [scan1]``, ``cp [scan2]``.
* **Save** often: **File > Save Experiment** keeps datasets, profiles,
  metadata, notes, Spaces and window layout in one ``.h5`` file. Autosave
  can keep a recovery copy: :doc:`saving`.
* **Remove** only affects the open experiment until you save. Removing a
  dataset removes its backup (``<name>_undo``) too, which could only
  restore it; the question says so.

See also: :doc:`metadata` · :doc:`importing` · :doc:`spaces`
