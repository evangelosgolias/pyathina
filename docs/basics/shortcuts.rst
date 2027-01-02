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

.. _command-search:

Find anything: ⌘K
-----------------

**⌘K** (**Help > Search Commands…**) finds a command by what you want to do.
Type it in your own words and press ↵.

.. figure:: ../_static/manual/command-search.png
   :alt: Search commands with the word "crop": four commands, Partition Every Layer first, and the manual.
   :width: 720px

   (1) What you want to do, (2) the commands for it, (3) the word each was found by,
   (4) where it is, and its key, (5) the same words in the manual, (6) **Pin** keeps a
   command in **Favorites**.

* **Many other names are known**, not only athina's: “flat field” finds
  **Normalise By Image**, “crop” finds **Partition**, “spectrum” finds **Plot
  z-profile**, “dichroism” finds **XMC(L)D**. The beginnings of words are enough, in
  any order and form (“averaging”), with British or American spelling.
* **Every entry of the menus is there**, and what they stand for. With a graph in
  front, “smooth” and “background” mean its spectrum, else the image.
* **A greyed command does not apply now.** The line below the list says what it
  needs: an image window, a graph in front, or something selected in the Data Browser.
* **↵ runs the chosen command** (↑ and ↓ choose another). When you mistyped a word, or
  no command has all your words, none is chosen yet, and the line below says what the
  list is for: ↵ chooses the first one, a second ↵ runs it. So it is with commands that
  change the data at once, such as **Flip Stack** or **Auto Drift**, and with those that
  replace or save the experiment, unless you typed their name.
* **Not a command?** The last row looks your words up in the online manual.

**Help > Commands** holds your **Favorites**, the **Recent** commands and **Keyboard
shortcuts...**, to change the keys.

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
     - Measure distances
   * - **A**
     - Average stack
     - **D**
     - Drift correction panel (automatic and manual)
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
     - Linked view: link two image windows
   * - **⇧C**
     - **Set settings**: those kept with **Get settings**
     - **⇧D**
     - Duplicate graph, with its dataset

Data Browser: ↵ display · ⌘R rename · ⇧⌘N new folder · ⌘F set current
folder · ⌘I metadata · ⌘D duplicate · ⇧⌘M make stack · ⌘⌫ remove · Space
details · ⇧⌘F filter. In **Edit data**, ⌘↵ applies the changes.

Experiment: ⌘N new · ⌘O open · ⌘S save · ⇧⌘S save as (the **File** menu) ·
⇧⌘I the **Import** window (File > Import > Import Window…). They work from
every window and are kept for these menus: no command can take them.

Windows: ⌘B brings the Data Browser to the front, or opens it again
(:ref:`close-data-browser`); ⌘W closes the front window and ⌘M minimizes it; ⇧D makes
the graph in front again, with a copy of its dataset (:ref:`duplicate-graph`); ⌘Y
(Ctrl+Shift+Y on Windows and Linux) changes the title of an image window or a
graph (:ref:`window-title`), or the name of a figure page; the **Window** menu
lists every open window — choose one to bring it to the front.

Images and graphs
-----------------

.. list-table::
   :widths: 30 70

   * - **⌘A** / double-click
     - Autoscale
   * - **Double-click** the numbers or the title of an axis, a name in the legend, a curve
     - Change how it looks (:doc:`../how_to_axes_legend`). Right-click > **Text…** for its font, size and color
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
     - Drawing tools: text, arrows and shapes on an image (:ref:`drawing`) or a graph
       (:ref:`drawing-on-graphs`)
   * - **⌘I**
     - Cursors A to D and their readout, like Igor's Show Info, on an image
       (:ref:`cursor-a`) or a graph of curves (:ref:`cursors-on-graphs`).
       **⌥ + arrows** move the one used last on an image, the arrows on a
       graph; **⇧-drag** moves both of a pair

**Edit > Undo** and **Redo** (⌘Z, ⇧⌘Z) act on the window in front and say
what they would undo: the typing in a field, the drawing, a step of Peak
fitting or the sum rules, the previous view of an image or graph, or the
Data Browser's last move.

While the drawing tools are open, **⌘A** selects every drawn object, **⌘Z**
and **⇧⌘Z** undo and redo drawing, **⌫** deletes the selection, the arrow
keys move it (⇧: 10 pixels) and **Esc** stops the current tool.

On Windows and Linux, read **Ctrl** for ⌘ and **Alt** for Option.

See also: :doc:`image_window` · :doc:`data_browser`
