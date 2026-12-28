.. _macros:

Macros
======

A macro is a function of your own that does several steps in one go: on one
file, or on a hundred, one after the other. athina makes the window that asks
for its arguments.

.. code-block:: python

   def averaged(file, method="Correlation", reference=0):
       """Load a stack, correct its drift and keep only the average."""
       stack = Load(file)
       moved = Drift(stack, method, reference)
       return Average(moved)

**Window > Scripts > My Macros…** opens your macros: one file, ``macros.py``. Every
function in it is an entry of **Window > Scripts**, and ⌘K finds it by its name. (Not
those whose name begins with ``_``: they are helpers for the others.)
The first time, the file holds four examples to try and to change: the function above,
the spectrum of a region, and XMCD from raw stacks, from files or from datasets.

.. figure:: _static/manual/my-macros.png
   :alt: My Macros with its list, the editor, New and Run
   :width: 100%

   My Macros

1. **The list** of your macros; a click goes to one.
2. **The file**, saved as you type.
3. **New** adds a macro to start from.
4. What is wrong, with its line, while something is.
5. **Run…** asks for the arguments of the macro the cursor is in.

.. _macro-from-history:

From the steps you did by mouse
-------------------------------

You need not write a macro yourself. Do the steps once with the menus and panels, then
choose **Window > Scripts > From History…** (also a button in My Macros). athina writes the macro
from the history of the dataset, back to the raw files:

.. code-block:: python

   def normalise_drift_average_xmcd(w1_file, w2_file, reference_file):
       """The steps of xmcd, from its history."""
       w1 = Load(w1_file)
       reference = Load(reference_file)
       w1 = Normalise(w1, reference)
       w1 = Drift(w1)
       w1 = Average(w1)
       w2 = Load(w2_file)
       w2 = Normalise(w2, reference)
       w2 = Drift(w2)
       w2 = Average(w2)
       result = XMCD(w1, w2)
       return result

.. figure:: _static/manual/macro-from-history.png
   :alt: The window From History with the macro of an XMCD image, checked
   :width: 75%

   From History, after **Check**

* **Check** runs the macro on the same raw data and compares the result with your
  dataset, value by value. Nothing of it stays in the experiment. **Add to My Macros**
  checks by itself when you have not, and asks before it adds a macro that gives other
  values.
* **Starts from**: *Files* loads the raw data, and you choose other files next time.
  *Datasets* takes raw datasets that are in the experiment.
* The settings are those you used: method, region, sizes. Change a number in the text to
  change it for all, or make it an argument.
* **What was done to a second image is in it, too**: the flat field, the other helicity,
  the stack whose drift was applied, also when you have removed them since.
* **A step that cannot be written is named in the window**, and the macro prints it each
  time it runs (``Left out: …``): a fit, for example, or a step on one layer of a stack.
* **Of what you typed in the console**, each command on a line of its own is written,
  in Python mode. Several lines typed together, a loop, and most lines of Igor mode are
  left out: write those into the macro yourself.
* Shifts and warps that you set by hand are written as they were, with a line that says
  so. They fit that image only; for others ``Drift(w2, reference=w1)`` measures the shift.

Datasets made with an older athina have shorter histories: how the second image of an
XMCD was made is known only while that image is in the experiment. **Check** tells you
whether the macro is right.

Run it on many files
--------------------

Choose **averaged…** in **Window > Scripts**, then **Browse…** and as many files as you like, or
drop them on the list.

.. figure:: _static/manual/macro-window.png
   :alt: The window made from the arguments of the macro averaged
   :width: 62%

   The window of the function above

* There is **one run for each file**. Its result is named after the file and the
  macro: ``w034_averaged``. A macro that takes all files in one run gives
  ``averaged_result``.
* Only **what the function returns** becomes a dataset. The raw stack and the
  corrected one are gone at its end; there is nothing to delete.
* **A drift that looks too large is not applied** (more than a tenth of the image and
  more than 8 pixels, as for the buttons). That file is left out, and the list at the end says so. **Run
  Again…** there opens the window again with the files that were left out, to try
  another method.
* **Cancel** ends the run, also in the middle of a loop of yours. What was done until
  then stays.
* When a run fails, nothing of it stays in the experiment, and athina shows the line
  of your function in which it happened.
* ``Undo()`` in the console takes back the last run.

.. figure:: _static/manual/macro-results.png
   :alt: The list at the end of a run for four files, one left out
   :width: 100%

   The list at the end: a double-click on a result shows it

What an argument becomes
------------------------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - In the function
     - In the window
   * - ``file``, ``raw_file``, ``path``
     - Files, with **Browse…**: one run for each. Two such arguments (``plus_file``,
       ``minus_file``) go together: as many files in each, paired in the order of the
       lists. The window names the pairs. A single file in one list is for all.
   * - ``files``
     - Files for one run, all together as a list: ``Load(files)`` makes one stack.
   * - ``folder``
     - A folder.
   * - ``stack``, ``image``, ``plus``: any other name with no ``=`` after it
     - A dataset, from a list. Those selected in the Data Browser are filled in, in the
       order you clicked them; select several for one argument, and there is a run
       for each.
   * - ``reference=0``, ``gain=1.5``
     - A whole number, a number.
   * - ``x``, ``y``, ``width``, ``height``
     - Whole numbers. With all four there is a button that takes the region drawn on
       the image in front.
   * - ``smooth=False``
     - A tick box.
   * - ``title="PEEM"``
     - Text.
   * - ``method="Phase"``
     - The list of the drift methods.
   * - ``side: ["left", "right"] = "left"``
     - A list of your own.
   * - ``flat=None``
     - May stay empty: a dataset, a number, or text in quotes.

Describe an argument in the function's text, as ``reference: the layer the others
are moved onto``, and this stands under its field.

What a macro can do
-------------------

Nearly everything the console's Python mode can (:doc:`console_guide`). One difference: a
macro does not know your datasets by their names. Give them as arguments, or write
``W("CL_raw")`` instead of ``CL_raw``, inside the function. And a name that you give in a macro (``a = …``) is no
dataset: return it, or ``Keep`` it.

* **athina's commands.** ``Load``, ``LoadTable``, ``Drift``, ``Average``, ``Normalise``, ``Flatten``,
  ``Background``, ``Smooth``, ``Bin``, ``Crop``, ``RotateImage``, ``XMCD``, ``Spectrum``,
  ``Export`` and others. They calculate as the buttons do. ``Repeat(stack, "threshold_image",
  method="otsu")`` makes any step again that **Repeat Processing** can.
* **Formulas with datasets**: ``(plus - minus) / (plus + minus)``, ``np.log(stack)``.
* **Python**: loops, conditions, ``np`` (numpy), ``xr`` (xarray), and what you import,
  scipy for example.

.. code-block:: python

   def xmcd_from_raw(plus_file, minus_file, flat):
       """XMCD of two raw stacks: flat field, drift, average, one laid onto the other."""
       plus = Average(Drift(Normalise(Load(plus_file), flat)))
       minus = Average(Drift(Normalise(Load(minus_file), flat)))
       minus = Drift(minus, reference=plus)
       return XMCD(plus, minus)

   def spectra(stack, folder, x=10, y=10, width=20, height=20):
       """The spectrum of a rectangle, as a dataset and as a text file."""
       curve = Spectrum(stack, x, y, width, height)
       Export(curve, folder, overwrite=True)
       return curve

The order counts. The flat field comes before the drift, since the detector does not
move with the sample. The two averages are laid onto each other before they are
compared: the sample has drifted between the two series, and a shift of one or two pixels
gives a false signal at every edge. That shift is measured on the edges in both images: a
border between two domains is an edge in both, whichever side is bright.

Good to know:

* To keep several results, return a list or a dictionary:
  ``return {"average": a, "spectrum": s}`` makes ``w034_average`` and
  ``w034_spectrum``. ``Keep(w, "name")`` keeps one on the way.
* A number or text that is returned stands in the list at the end, and so does what you
  ``print``.
* **A dataset that you give to a macro stays as it is**, also when the macro changes the
  stack it got (``stack -= 104``). ``W("name")`` is the dataset itself: a change of it stays.
* ``KillWaves(stack)`` deletes a dataset that is in the experiment, with its backup:
  after ``average = Average(Drift(stack))``, say, when only the average is to stay.
  ``Undo()`` brings both back.
* In the console a macro is called by its name: ``a = averaged("w034.tif")``. Or
  ``Run("averaged", ["w034.tif", "w035.tif"])`` does what its window does, for each file.
  **To Console** in the window writes that line for you.

Your file, and nobody else's
----------------------------

``macros.py`` is a file on your computer, not in your experiment: **Show in Finder** in My
Macros (**Show in Folder** on Windows and Linux) leads to it, and you can work on it in
another editor, too. Beside it,
``macros.py.bak`` is the file as it was before My Macros changed it, and
``macros.py.mine`` the text of the window when you chose to load the file instead.

**An experiment never brings macros along.** Opening somebody else's experiment adds
no command and runs no code. The history of a result keeps the call and the text of
the macro as it was then, to read: so you know later what was done.

A macro can do whatever Python can on your computer. Put only functions into your file
that you understand, or that come from someone you trust.

Igor Pro's own ``Macro`` and ``Function`` code does not run in athina.
