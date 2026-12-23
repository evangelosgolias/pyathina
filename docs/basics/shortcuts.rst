Hotkeys and shortcuts
=====================

Most commands have a single-key shortcut. They act on the front image window
or the Data Browser selection, and never while you type in a field, a table
or a list (other than the Data Browser's), or have a menu open.

.. figure:: ../_static/manual/shortcuts.png
   :alt: The keyboard shortcut list.
   :width: 560px

   **⇧⌘H** (or ⌘/, **Help > Keyboard Shortcuts**, or the keyboard icon in
   the Data Browser) shows every shortcut.

1. **Filter** — type a word, a key such as ``shift+d``, or press a shortcut to
   find what it does.
2. **The list** — command keys, general keys and mouse actions. **Edit
   shortcuts…** changes them.

Find anything: ⌘K
-----------------

**⌘K** opens the **command palette**: type part of a name (“drift”,
“xmcd”) and press ↵; “plot” lists every plot.
**Help > Command Palette…** opens it too. **Utilities > Commands** also holds
**Keyboard shortcuts...**, **Favorites** and **Recent**.

Default keys
------------

.. list-table::
   :header-rows: 1
   :widths: 14 36 14 36

   * - Key
     - Command
     - Key
     - Command
   * - **Z**
     - Plot z-profile
     - **X**
     - Calculate XMC(L)D
   * - **L**
     - Plot line profile
     - **⇧X**
     - Interactive XMCD
   * - **P**
     - Plot plane profile
     - **I**
     - Measure distance
   * - **A**
     - Average stack
     - **D** / **⇧D**
     - Auto / manual drift panel
   * - **B**
     - Remove background
     - **⇧B**
     - Restore from backup
   * - **⇧R**
     - Resampling
     - **⇧F**
     - FFT of image or stack
   * - **⇧E**
     - Extract stack layers
     - **⇧O**
     - Copy active image
   * - **S** / **⇧S**
     - Apply / save view
     - **R**
     - Contrast/range panel
   * - **N**
     - Square image
     - **⇧L**
     - Link graph sliders
   * - **⇧C**
     - Apply grabbed settings (**Grab default**)
     -
     -

Data Browser: ↵ display · ⌘R rename · ⇧⌘N new folder · ⌘F set current
folder · ⌘I metadata · ⌘D duplicate · ⇧⌘M make stack · ⌘⌫ remove · Space
details · ⇧⌘F filter. In **Edit data**, ⌘↵ applies the changes.

Experiment: ⌘N new · ⌘O open · ⌘S save · ⇧⌘S save as (the **File** menu) ·
⇧⌘I the **Import** window (File > Import > Import Window…). They work from
every window and are kept for these menus: no command can take them.

Windows: ⌘B brings the Data Browser to the front, or opens it again
(:ref:`close-data-browser`); ⌘W closes the front window and ⌘M minimizes it; ⌘Y
(Ctrl+Shift+Y on Windows and Linux) changes the title of an image window or a
graph (:ref:`window-title`); the **Window** menu lists every open window —
choose one to bring it to the front.

Images and graphs
-----------------

.. list-table::
   :widths: 30 70

   * - **⌘A** / double-click
     - Autoscale
   * - **⌘Z**
     - Previous view (in the Data Browser: undo the last move)
   * - **⌘C**
     - Copy the figure with axes
   * - **⇧⌘E**
     - Export graphics: the figure at a size and resolution you choose
       (:ref:`export-graphics`)
   * - Drag / click inside
     - Marquee / its menu
   * - **Shift-drag** / **Shift-click** outside
     - Draw / remove the ROI
   * - **Option-drag**
     - Pan
   * - Scroll / **Shift-scroll**
     - Change layer / zoom
   * - **← / →** (⇧ for 10)
     - Previous / next layer
   * - **↑ / ↓** (⇧ for 10)
     - Next / previous chunk (4D data)
   * - **⌘⌫** in an image window
     - Close it and remove its dataset (asks first)
   * - **⌘T**
     - Drawing tools: text, arrows and shapes (:ref:`drawing`)
   * - **⌘I**
     - Cursor A and its readout, like Igor's Show Info (:ref:`cursor-a`);
       **⌥ + arrows** move it on an image, the arrows on a graph

**Edit > Undo** and **Redo** (⌘Z, ⇧⌘Z) act on the window in front and say
what they would undo: the typing in a field, the drawing, a step of Peak
fitting or the sum rules, the previous view of an image or graph, or the
Data Browser's last move.

While the drawing tools are open, **⌘A** selects every drawn object, **⌘Z**
and **⇧⌘Z** undo and redo drawing, **⌫** deletes the selection, the arrow
keys move it (⇧: 10 pixels) and **Esc** stops the current tool.

On Windows and Linux, read **Ctrl** for ⌘ and **Alt** for Option.

See also: :doc:`image_window` · :doc:`data_browser`
