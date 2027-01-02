Python scripting
================

Wave console
------------

**Window > Scripts > Python Console**, or the console icon next to
**Import** in the Data Browser (click again to close it), opens a command line
on the experiment. Every dataset in the current Data Browser folder is a *wave*
you can use by name, and assignments are stored in the experiment.

The switch at the top of the window chooses how the line is read:

**Python** (the default)
   Real Python with the waves available by name: in IPython where it is
   installed (:ref:`ipython-console`), else on a plain command line.

**Igor Pro emulation**
   Igor Pro's command line: wave assignments with ``p q r`` and ``x y z``,
   ``w[row][column][layer]`` indexing and subranges, operations with flags
   (``Make/O/N=(100,100) img``), Igor's functions, operators and strings.

The choice is remembered. Waves, variables and the command history stay when
you switch.

**Tab** completes what you began, in both modes: as far as all suggestions
agree, then each further Tab puts the next one there, in a circle. **Shift+Tab**
goes back, **Esc** gives back what you typed, and any other key goes on from the
suggestion that stands there. It knows the waves, data folders (``cd("ra``,
``root:raw:w``), commands, functions and variables, in Python also what belongs
to a wave or a module (``w1.me``, ``np.lin``).

The text above the console **helps with the command you are typing**: what it
takes, and what it does (``Smooth(``, ``np.percentile(``, ``Make/``), also while
you go through suggestions; for a wave its size, type and axes. While no command
is typed it says what the console is for.

The **?** button at the top right (or **F1**) opens the guide to the current
mode as a panel beside the command line; the window widens to make room. Its
search field filters the commands, and clicking a command or an example puts
it on the command line. The guide follows the mode switch and stays open the
next time if you leave it open. :doc:`console_guide` is the same guide in this
manual.

To run several steps again and again, or on many files, make them a function and a
command of athina: :doc:`macros`.

Both modes
~~~~~~~~~~

* **Names.** Waves are looked up in the current folder, ignoring case.
  Names that are not valid Python get an alias (``source [bin]`` becomes
  ``source_bin``; ``ls`` shows the aliases). Of two that would get the same
  one, the second has a number behind it, after two underscores (``XAS mu+``
  is ``XAS_mu``, ``XAS mu-`` is ``XAS_mu__2``). While athina is open an alias
  stays with its wave.
* **Storing.** Assigning array data to a new name stores it as a wave in the
  current folder; assigning to an existing wave changes it (images stay
  images, profiles stay profiles). Names starting with ``_`` stay plain
  variables (``_tmp = w1 * 0``).
* **Arithmetic** is point by point, as in Igor, even when two waves have
  different axis values. A new wave keeps the axes and metadata of the first
  wave of the same shape; a single image counts as a stack of one layer
  (``w1[1] - dark`` has those of ``w1``). numpy's functions that work point by
  point, such as ``np.where(w1 > 0, w1, 0)``, ``np.clip``, ``np.nan_to_num`` and
  ``np.angle``, keep the axes too, and the unit where the result holds values
  of the wave: a phase, ``np.interp(w1, …)``, ``np.where(w1 > 0, 1, 0)`` or
  ``w1 > 0`` has none. What others give (``np.stack``, ``np.sort``) and
  ``w1.values`` have no axes: under a new name they are stored with pixels and
  layers counted from 0. Waves of whole numbers (8- and 16-bit images) are
  worked out in double precision, so nothing wraps around. ``np`` (numpy) and
  ``w1.xr`` (the xarray data) work in both modes.
* **Undo** reverts the last command line that changed, created, renamed,
  moved or killed waves or data folders (up to 10 lines back; fewer when the
  waves of before them take more than a quarter of the computer's memory).
* **History.** Every stored wave records the command text and its source
  waves in its provenance.

``session``, ``data``, ``np`` and ``xr`` remain available for the scripting
API below.

Python
~~~~~~

Commands are ordinary functions, so they take parentheses, and names and paths
are given as text (all of them are in :doc:`console_guide`). Indexing follows numpy: a stack is ``w1[layer, row,
column]``, 4D data ``w[chunk, layer, row, column]``, and a single image is a
stack with one layer. As in numpy, arithmetic in place on a part changes the
wave it was taken from (``for _layer in w1: _layer -= _layer.mean()``), but
only on the line that takes the part: a part kept in a variable is a copy on
the next line. A comparison is stored as 1 and 0, and as an index it picks the
points where it is 1 (``mask = w1 > 5``, then ``w1[mask] = 0``). Comments
start with ``#``.

.. code-block:: python

   ls()                            # waves and folders here
   xmcd = (cp - cm) / (cp + cm)    # new wave in the current folder
   w1 *= 2                         # changes w1 itself
   w1[0] = 0                       # first layer set to zero
   cd("..")
   Duplicate(w1, "w1_copy")
   w2 = Smooth(w1, 5)              # returns a new wave
   Display(w2)
   W("root:other:name")            # any wave by name or path
   Undo()
   Commands()                      # the command list

A transposed wave becomes a dataset or a file as the line shows it, each axis
with its own values and unit: ``w1[0].T`` and ``w1.swapaxes(1, 2)`` exchange rows
and columns, as ``RotateAxes(w1, "YXZ")`` does, and ``np.moveaxis(w1, 0, -1)``
makes columns of the layers. Text, shapes, marks and saved drift corrections of
the old rows and columns stay behind.

A wave has the methods of a numpy array (``w1.reshape(3, -1)``, ``w1.ravel()``,
``w1.sort()``), and functions of numpy, scipy or scikit-image take it as one
(``threshold_otsu(w1)``). What differs from an array: arithmetic, the wave's
methods and numpy's functions (``np.diff(w1, axis=0)``, ``np.dot(w1, w2)``) work
8- and 16-bit counts out in double precision, also what is worked out of the
counts that such a function hands on (``np.clip(w1, 0, 200) - 104``), and
``isinstance(w1, np.ndarray)``
is False, for these too: where a function insists (those of OpenCV and Pillow do), give it
``np.asarray(w1)``, ``np.asarray(np.clip(w1[0], 0, 200))``. That and
``np.array(w1)`` are plain arrays, whose counts wrap around. Functions of
scipy and scikit-image, and yours in ``w1.pipe(f)``, get the counts as they are,
and some of scipy's (``ndimage.sobel``) then give whole numbers of the same size,
which wrap around: give those ``w1.astype(float)``.

.. _load-table:

Columns of a text or JSON file
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``Load(file)`` reads a text file by itself. ``LoadTable`` takes the columns you name, as
**File > Import > Table…** does (:ref:`import-table`):

.. code-block:: python

   loop = LoadTable("loop.csv", x="field", y="signal")      # one curve, by the names
   up, down = LoadTable("loop.csv", x=0, y=[1, 3])          # two, by number: 0 is the first
   loop = LoadTable("loop.csv", 0, 1, separator="semicolon", decimal=",", names=3, first=5)
   loop = LoadTable("loop.csv", 0, 1, names=["field", "signal"])
   xmcd = LoadTable("scan.json", "energy", "xmcd", table="scan/data")
   image = LoadTable("matrix.txt", as_image=True)

* Without ``y`` it gives all other columns with numbers, as a list. ``x=None``: over the
  point numbers.
* ``separator`` (``"tab"``, ``"comma"``, ``"semicolon"`` or ``"blanks"``), ``decimal``,
  ``names`` (their line, 0 for none) and ``first`` (the first line of numbers, from 1) are
  found in the file where you do not give them.
* ``table``: which one of several in a JSON file; without it the longest.
* ``as_image=True``: one image of all columns with numbers, or of those in ``y``.

.. _console-folders:

Data folders, as in a shell
~~~~~~~~~~~~~~~~~~~~~~~~~~~

In the Python mode ``ls``, ``ll``, ``cd``, ``pwd``, ``mkdir``, ``rmdir``, ``mv``,
``cp`` and ``rm``, typed as in a shell, work on the data folders and datasets of
the experiment:

.. code-block:: text

   mkdir raw                 # a data folder in the experiment
   mv w1 w2 raw              # two datasets into it
   cd raw
   ll                        # what is in it, with type, points and memory
   cp -r root:raw root:kept  # a copy of the folder with all that is in it
   rm tmp*                   # several datasets: asks first
   Undo()                    # and brings them back

* A path goes down with ``/`` or ``:`` (``raw/2026``, ``root:raw:2026``) and up
  with ``..``. A name with a space goes in quotes (``cd "my data"``). ``*``, ``?``
  and ``[ab]`` stand for several names. **Tab** completes them.
* ``mv`` and ``cp`` write over nothing: they stop where the name is taken.
* ``rm -r`` on a folder with datasets in it, and ``rm`` with a pattern that finds
  several, ask first; ``rm -rf`` does not. ``Undo()`` takes back what these
  commands change; you stay in the folder you went to with ``cd``.
* ``cp -r`` copies a folder with its note and all datasets in it, without their
  backups.
* They can stand among lines of Python, also in a loop, with a variable in
  braces: ``mkdir run{k:02d}``. A command that cannot be done stops the cell
  there.
* What is Python stays Python: ``cp - cm`` subtracts two images, and where a
  dataset or variable is called ``cp``, its name alone shows it. ``ls()``,
  ``cd("raw")`` and ``pwd()`` do the same as ``ls``, ``cd raw`` and ``pwd``.

:doc:`console_guide` lists them all.

.. _ipython-console:

IPython
~~~~~~~

With IPython the Python mode is IPython's own console, inside athina::

   pip install "pyathina[ipython]"

Without it, the Python mode is the plain command line described above. The
:ref:`standalone app <standalone-app>` brings IPython along from version 1.60.0
on; an app downloaded before, which has updated itself since, has the plain
command line until you download the app again.

.. code-block:: text

   root In [1]: xmcd = (cp - cm) / (cp + cm)      # datasets by name, a new dataset
   root In [2]: xmcd.mean(axis=(1, 2))
   root In [3]: %timeit np.fft.fft2(cp[0])        # IPython's commands
   root In [4]: import matplotlib.pyplot as plt
           ...: plt.plot(xmcd.xr.z, xmcd.mean(axis=(1, 2)));   # over its z axis, here in the console
   root In [5]: Smooth?                           # what it is
   root In [6]: Undo()                            # takes back the last cell that changed data
   root In [7]: mkdir raw                         # a data folder in the experiment
   root In [8]: cd raw
   root:raw In [9]: !mkdir results                # with ! or %: a folder on the disk
   root:raw In [10]: %cd results

**Enter** at the end of what you typed runs it, **Ctrl+Enter** (Control on a Mac
too) goes on in a new line, and **Shift+Enter** runs all lines wherever the
cursor is.

Everything of IPython is there: several lines in a cell, ``In`` and ``Out``,
``_``, ``%run``, ``%history``, ``await``. What is athina's:

* **Names.** Every array you give a name becomes a dataset in the current data
  folder, also in a script run with ``%run``; names that begin with ``_`` stay
  variables (``_tmp = np.asarray(w1)`` is a plain numpy array). A script that uses
  your datasets or athina's commands by name needs ``%run -i script.py``. A cell
  or a script is one step for ``Undo()``.
* **Two kinds of folders.** ``ls``, ``cd raw`` and ``mkdir raw`` are about the
  data folders of the experiment (:ref:`console-folders`), and the prompt shows
  the one you are in. With ``!`` or ``%`` in front a command is about the disk:
  ``!ls``, ``!mkdir raw``, ``!cp a.txt b.txt``. There ``%cd ~/data`` goes to a
  folder, and ``%pwd`` tells which it is.
* **Deleting files asks first.** Nothing brings back what ``rm`` deletes on the
  disk, not even ``Undo()``. So when ``!rm``, ``%rm`` or an ``rm`` in a ``%%bash``
  cell is about to delete something, also behind a ``cd`` or in a loop, the command
  waits, and athina shows the files and folders, with the number of files in them.
  **Cancel** ends the command there. **Move to Trash** does that instead, and the
  command goes on. Your home folder, a whole disk and the folders around them are
  refused.

  Which files ``find -delete``, ``xargs rm``, ``sudo rm``, ``git clean`` and
  ``rsync --delete`` take, athina cannot tell: it shows the command and asks before
  it starts. On Windows it always asks before the start, and shows the files where
  ``del`` or ``rd /s`` names them.

  athina does not see what a *script* deletes (``!sh tidy.sh``), or Python itself
  (``shutil.rmtree``, ``os.remove``), and which files ``mv``, ``cp`` and ``>`` write
  over. There it does not ask.
* **A shell command gets no keyboard.** One that takes longer runs beside a window
  with **Cancel**, which ends it with all it started. ``input()`` cannot be
  answered.
* A long calculation in Python itself stops athina until it is done.
* ``Out`` keeps no results larger than 32 MB, but for the last (``_``).
* ``exit`` closes the console, not athina. Your own IPython profile is not read;
  the console keeps a history of its own (↑, ``%history -g``).

Igor Pro emulation
~~~~~~~~~~~~~~~~~~

This mode follows the command line described in the Igor Pro manual (*Working
with Commands*, *Waves*, *Multidimensional Waves* and the command reference).
Commands typed as in Igor work as in Igor; differences are listed at the end.

.. code-block:: igor

   Make/O/N=(256,256) ramp = x + 10*y
   SetScale/P x 0, 0.05, "µm", ramp; SetScale/P y 0, 0.05, "µm", ramp
   Duplicate/O cp, xmcd; xmcd = (cp - cm)/(cp + cm)
   ImageStats/BEAM/R=roi stack     // average spectrum in the ROI → W_ISBeamAvg
   Print mean(ramp), WaveMax(ramp)
   printf "%.3f eV\r", DimOffset(stack, 2)

Command line
^^^^^^^^^^^^

* One line holds one or more commands separated by ``;``. ``//`` starts a
  comment (``#`` too). Names of waves, variables, operations and functions
  ignore case.
* A command is an *assignment* (``wave1 = sin(x)``, ``var1 += 2``), an
  *operation* (``Make/O/N=512 wave1``), or an expression, whose value is
  printed as ``Print`` would.
* Lines that are pasted together run one after the other, as one step for
  ``Undo``.
* Execution stops at the first error, as in Igor. An error is
  printed as ``error: …``.
  An operation on several waves (``Sort energy, energy, signal``) that
  refuses one of them changes none.
* ``Print`` writes numbers with six significant digits after two spaces
  (``  0.333333``); ``Print/D`` gives 15 digits; waves print as
  ``  w[0]= {1,2,3}``.

Dimensions
^^^^^^^^^^

Igor's dimensions are athina's axes:

.. list-table::
   :header-rows: 1
   :widths: 18 18 14 14 36

   * - Igor dimension
     - Name
     - Index
     - Scaled value
     - athina axis
   * - 0
     - rows
     - ``p``
     - ``x``
     - x (horizontal)
   * - 1
     - columns
     - ``q``
     - ``y``
     - y (vertical)
   * - 2
     - layers
     - ``r``
     - ``z``
     - z (stack layers, often energy)
   * - 3
     - chunks
     - ``s``
     - ``t``
     - t (chunks of 4D data, often time)

A single image (one layer) is a 2D wave and a stack with one chunk a 3D wave;
profiles are 1D. Elements are ``w[row][column][layer][chunk]``, so
``stack[100][200][p]`` is the spectrum at x index 100, y index 200, and
``Make/N=(rows, columns, layers, chunks)`` sizes a new wave the same way.
Scaling (``SetScale``, ``DimOffset``, ``DimDelta``) is the athina axis
calibration.

4D waves work as in Igor: ``ts = s`` numbers the chunks, ``SetScale/P t 0,
0.5, "s", ts`` calibrates them, ``DimSize(ts, 3)`` counts them and
``Concatenate {stack1, stack2}, ts`` joins 3D waves of one size into chunks.
``ImageTransform/CHIX=n getChunk ts`` extracts a chunk as ``M_Chunk``;
``setChunk`` and ``insertChunk`` (with ``/D=wave``) put one back, and
``MatrixOp`` has ``chunk(w, n)`` and ``layerStack(w, n)``.

Wave assignments
^^^^^^^^^^^^^^^^

The right side is evaluated for every point of the destination (athina does
all points at once). ``p q r`` are the point's row, column and layer and
``x y z`` their scaled values. A wave named on the right side gives its value
at the same ``p q r``; ``w[i][j]`` reads point numbers and ``w(x)(y)`` scaled
values.

.. code-block:: igor

   wave0 = sin(x)                  // every point
   wave0[0,99] = wave1[100 + p]    // points 0 to 99
   wave0[0,98;2] = 1               // every second point
   wave0[51,*] = 27                // * or INF: to the last point
   wave0(1,10) = 92                // X from 1 to 10
   wave3D[2][][1,2] = 3            // [] is a whole dimension
   img = stack[p][q][10]           // layer 10 of a stack
   stack[][][0] = img[p][q]        // and back
   yData = calibration(xData)      // linear interpolation in a 1D wave
   w = w[p]==0 ? NaN : w[p]
   cs[1,] += cs[p-1]               // running sum: earlier points are already set

* The destination keeps its size, number type and scaling. Integer waves
  round, halves away from zero, as in Igor. The right side is worked out in
  double precision, whatever the number types of its waves.
* Indices past the ends of a source wave stop at the first or last point and
  print a warning (Igor's "index out of range"). A NaN index reads NaN; on
  the left side of an assignment it is an error.
* 1D waves interpolate linearly between points (``w[1.75]``, ``w(x)``); waves
  with more dimensions return the nearest element. ``Interp2D`` and
  ``Interp3D`` interpolate in images and stacks, angles the short way.
* Where x goes up and down again, as in a field loop, there are several values
  at one x: ``w(x)``, ``x2pnt``, ``area``, ``faverage`` and ``interp`` say so
  and give none. Take one branch first: ``Duplicate/R=[0,20] loop, up``.
  A spectrum scanned up and down, or with several readings at every energy, is
  one curve for ``area`` and ``faverage``: readings at one energy count as
  their mean. In other curves two values at one x are a step.
* ``w = {1,2,3}`` sets the values and size from a list (``{{…},{…}}`` gives
  columns); ``w[5] = {5,6,7}`` and ``w[][1] = {…}`` add rows or columns when
  needed. ``dest[indexWave] = expr`` and ``dest[indexWave] = {valueWave}``
  set the listed points one after another: ``counts[bins] += 1`` adds 1 as
  often as ``bins`` lists a point.
* When the right side reads the destination at other points (``w[p-1]``,
  ``stack[p][q][r-1]``), the points are set one by one in order (rows, then
  columns, layers and chunks), so earlier results are seen, as in Igor. So
  ``stack = stack[p][q][r]/stack[p][q][0]`` makes layer 0 equal to 1 first and
  then divides the other layers by 1; the console prints a note when a command
  reads such a point. To use the values before the command, read a copy
  (``Duplicate stack, old``). More than 200,000 such steps are refused with a
  message.
* ``x``, ``p``, ``y``, ``z``, ``q`` and ``r`` mean the destination's point.
  ``x`` and ``p`` can also be variables outside wave assignments, as in Igor;
  ``y z q r`` cannot. ``t`` and ``s`` are the chunk of a 4D destination; for
  waves without chunks they are 0 unless you make variables with these
  names. A wave with one of these names is ``'x'``.
* The right side is evaluated in the destination's data folder.

Operators
^^^^^^^^^

From highest to lowest precedence, as in Igor:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Operators
     - Meaning
   * - ``^`` ``<<`` ``>>``
     - power, bit shifts (left to right: ``2^3^2`` is 64)
   * - ``-`` ``!`` ``~``
     - negation, logical and bitwise not (``-a^b`` is ``-(a^b)``)
   * - ``*`` ``/``
     - multiplication, division
   * - ``+`` ``-``
     - addition (also joins strings), subtraction
   * - ``==`` ``!=`` ``>`` ``<`` ``>=`` ``<=`` ``&`` ``|`` ``%^``
     - comparisons (1 or 0) and bitwise and, or, xor; right to left
   * - ``&&`` ``||`` ``? :``
     - logical and, or, conditional; left to right (``1 ? 2 : 3 ? 4 : 5`` is 4)
   * - ``$``
     - a string as a name: ``$"wave0"``, ``$("w" + num2str(i))``

The ``:`` of ``? :`` needs spaces around it; ``a:b`` is a data folder path.
Assignments use ``=``, ``+=``, ``-=``, ``*=`` and ``/=``.

Names, strings and variables
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``'liberal name'`` is a wave whose name has spaces or other characters
  (``'source [bin]' *= 2``), or a string where the name has an apostrophe
  (``$"John's sample" *= 2``). Paths reach other folders:
  ``root:'Run 1':wave1``, ``:sub:wave1``, ``::wave1`` (the parent folder).
* ``x``, ``y``, ``z``, ``t``, ``p``, ``q``, ``r`` and ``s`` are the destination's
  point, as in Igor. In an expression a wave that has such a name takes
  quotes (``w = 's' * 2``, ``'s' += 1``).
* athina names may hold ``:``, which Igor's cannot: a dataset loaded from an
  HDF5 file is named after its path (``'scan.ptyr:/content/obj/data'``).
  A quoted name or ``$str`` with ``:`` means the dataset called so when
  there is one, else a path (``'sub:wave1'``).
* ``$str`` uses a string as a name, also in operations
  (``Make $str``, ``Duplicate w, $("w_" + num2str(3))``).
* Text takes double quotes with Igor's escapes (``\r``, ``\t``, ``\"``,
  ``\u2022``) and ``U+2022`` literals. ``str[0,4]`` gives characters 0 to 4;
  ``str[0,4] = "hi"`` replaces them.
* ``Variable v1 = 1.1, v2 = 2*v1`` and ``String s = "text"`` make console
  variables (``Variable/C`` complex ones). ``name = number`` also makes one.
  Variables are shared with the Python mode and kept while the console is
  open; they are not saved in the experiment.

Operations
^^^^^^^^^^

Flags follow the operation name (``/O``, ``/N=(10,20)``, ``/R=[0,99]``,
``/B={0,1,100}``); numeric expressions in flags need parentheses, as in Igor.
A flag the operation does not take, or a mode it does not have
(``Smooth/E=7``), stops it with a message that names the flags it takes;
window commands such as ``Display/K=1`` ignore their flags.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Group
     - Operations
   * - Waves
     - ``Make``, ``Duplicate`` (``/R`` subranges), ``Redimension``,
       ``SetScale``, ``CopyScales``, ``KillWaves``, ``Rename``, ``MoveWave``,
       ``InsertPoints``, ``DeletePoints``, ``Concatenate``, ``Note``
   * - Analysis
     - ``WaveStats``, ``Smooth`` (binomial, ``/B`` box, ``/M`` median,
       ``/S`` Savitzky-Golay), ``Differentiate``, ``Integrate``, ``Sort``,
       ``MakeIndex``, ``IndexSort``, ``Reverse``, ``Rotate``, ``Extract``,
       ``Histogram``, ``FindLevel``, ``FindLevels``, ``FindPeak``, ``FFT``
       (``/MAG``, ``/OUT=2…7``)
   * - Images and stacks
     - ``ImageStats`` (``/BEAM`` spectra in an ROI, ``/P`` layer, ``/C`` chunk, ``/R`` ROI
       wave with 0 inside, ``/G`` rectangle), ``ImageTransform`` (getPlane,
       getBeam, getRow, getCol, sumPlane, sumPlanes, averageImage,
       x/y/zProjection, sumAllRows, sumAllCols, flipRows, flipCols,
       flipPlanes, removeZplane, transposeVol), ``MatrixFilter`` /
       ``ImageFilter`` (avg, gauss, median, min, max, sharpen, point,
       FindEdges), ``MatrixTranspose``, ``MatrixOp`` (``x``, ``.``, ``^t``,
       ``^h`` and Igor's matrix, layer, row and column functions, listed in
       :doc:`console_guide`)
   * - Text and variables
     - ``Print``, ``printf``, ``sprintf``, ``Variable``, ``String``,
       ``KillVariables``, ``KillStrings``, ``SplitString``, ``Execute``
   * - Data folders
     - ``SetDataFolder`` (``cd``), ``NewDataFolder``, ``KillDataFolder``,
       ``pwd``, ``Dir``
   * - Windows
     - ``Display``, ``NewImage``, ``AppendToGraph``, ``AppendImage`` open a
       athina viewer per wave; ``Edit`` opens Edit data
   * - Others
     - ``FastOp`` and ``MultiThread`` (run the assignment),
       ``SetRandomSeed``, ``Abort``, ``DoAlert`` (prints its message),
       ``Silent``, ``PauseUpdate``, ``ResumeUpdate``, ``DoUpdate``, ``Beep``,
       ``Sleep`` (no effect),
       ``WAVE``/``NVAR``/``SVAR``/``DFREF`` (accepted, as on Igor's command
       line)

Operations that store results set Igor's ``V_`` variables (``V_avg``,
``V_LevelX``, ``V_flag`` …) and create Igor's output waves
(``W_ISBeamAvg``, ``M_ImagePlane``, ``W_FindLevels``, ``W_Histogram`` …) in
the current data folder.

Functions
^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Group
     - Functions
   * - Math
     - ``abs``, ``sign``, ``sqrt``, ``exp``, ``ln``, ``log`` (base 10),
       ``alog``, trigonometric and hyperbolic functions and their inverses,
       ``atan2``, ``floor``, ``ceil``, ``round``, ``trunc``, ``mod``,
       ``min``, ``max``, ``limit``, ``numtype``, ``sinc``, ``sawtooth``,
       ``erf``, ``erfc``, ``gauss``, ``gamma``, ``gammln``, ``factorial``, ``binomial``,
       ``Pi``, ``e``, ``NaN``, ``Inf``, ``DateTime``, ``ticks``, ``cmplx``, ``real``,
       ``imag``, ``conj``, ``cabs``, ``magsqr``
   * - Noise
     - ``gnoise``, ``enoise``, ``poissonNoise``, ``expNoise`` (a new value
       for every point)
   * - Waves
     - ``numpnts``, ``WaveDims``, ``DimSize``, ``DimOffset``, ``DimDelta``,
       ``leftx``, ``rightx``, ``deltax``, ``pnt2x``, ``x2pnt``,
       ``ScaleToIndex``, ``IndexToScale``, ``sum``, ``mean``, ``median``,
       ``Variance``, ``WaveMax``, ``WaveMin``, ``area``, ``faverage``,
       ``norm``, ``interp``, ``Interp2D``, ``Interp3D``, ``BinarySearch``,
       ``BinarySearchInterp``, ``WaveUnits``, ``WaveType``, ``NameOfWave``,
       ``WaveExists``, ``note``
   * - Text
     - ``num2str``, ``num2istr``, ``str2num``, ``strlen``, ``strsearch``,
       ``ReplaceString``, ``UpperStr``, ``LowerStr``, ``TrimString``,
       ``RemoveEnding``, ``char2num``, ``num2char``, ``CmpStr``,
       ``StringMatch``, ``GrepString``, ``SelectString``, ``SelectNumber``,
       ``date``, ``time``, ``Secs2Date``, ``Secs2Time``, ``date2secs``
   * - Lists
     - ``ItemsInList``, ``StringFromList``, ``AddListItem``,
       ``RemoveFromList``, ``WhichListItem``, ``ListMatch``, ``SortList``,
       ``StringByKey``, ``NumberByKey``
   * - Objects
     - ``WaveList``, ``VariableList``, ``StringList``, ``exists``,
       ``GetDataFolder``, ``DataFolderExists``, ``DataFolderDir``,
       ``CountObjects``, ``IgorVersion``

``sum``, ``mean``, ``WaveMax`` and the other wave functions take Igor's
optional X range (``mean(w, x1, x2)``) and, like Igor, treat images and stacks
as 1D (rows varying fastest). ``Commands`` lists everything with its syntax,
and :doc:`console_guide` describes each one.

athina additions
^^^^^^^^^^^^^^^^^^

* ``new = expression`` with a name that does not exist makes a wave (array
  data, with the scaling of the first wave of its shape) or a variable;
  Igor would need ``Make``, ``Duplicate`` or ``Variable`` first. The wave is
  in double precision, or in single precision where all waves in the
  expression are (as imported images) and the values fit.
* ``Bin``, ``Crop``, ``Average``, ``SelectLayers``, ``RemoveLayers``,
  ``RotateAxes`` and ``Edges`` work as operations (``Bin w1, 2`` changes
  ``w1``) and as functions (``w2 = Bin(w1, 2)`` makes ``w2``). On 4D waves
  they work on every chunk.
* ``Undo`` reverts the last command line; ``ls`` lists the folder with sizes
  and aliases; ``Commands`` lists operations and functions.
* Outside wave assignments, ``stack[][][5]`` returns that part as a new wave
  (``layer5 = stack[][][5]``).
* ``w1.xr``, ``np.mean(w1)`` and other Python attributes and functions can be
  used in expressions; ``W("root:other:name")`` returns any wave.
* The Igor wave note (``Note``, ``note()``) is the dataset note shown in
  athina's metadata window.

Differences from Igor Pro
^^^^^^^^^^^^^^^^^^^^^^^^^

* athina waves are numeric with one to four dimensions, real or complex
  (``Make/C``; single or double precision, no complex integers); there are
  no text waves. A single image counts as 2D even
  if it came from a 3D wave, and one chunk as 3D (``Make/N=(10,10,5,1)`` is a
  3D wave).
* An expression is complex where its values are, whatever its destination.
  Igor works in complex numbers as soon as the destination is complex: there
  ``cw = gnoise(1)`` is noise in both parts and ``cw = sqrt(-1)`` is i. In
  athina write ``cmplx(gnoise(1), gnoise(1))`` and ``sqrt(cmplx(-1, 0))``.
* No dependency formulas (``:=``), user functions, macros or flow control
  (Igor allows those only in procedures, not on the command line).
* Graph, table and layout commands (``SetAxis``, ``Label``…) and some
  analysis operations (``CurveFit``, ``Resample``,
  ``Convolve``…) are not available; they report so. ``ModifyGraph`` and
  ``ModifyImage`` take only the complex display modes (``cmplxMode``,
  ``imCmplxMode``), and ``ModifyGraph`` takes ``noLabel``.
* ``FFT`` and ``IFFT`` give what Igor Pro 9.05 gives (checked there): the
  forward transform is Σ f[k] exp(+2πi kn/N), the conjugate of numpy's,
  and IFFT its inverse. Where Igor's reference pages say otherwise, athina
  follows Igor itself: IFFT rotates a complex result's input back by N/2
  whatever its first x (unless ``/Z``) and turns the units back (Hz → s,
  1/m → m) instead of setting s; ``/OUT=6`` and ``7`` double \|F\|² at every
  frequency but zero and the Nyquist frequency. Igor's waves have even steps
  only; on an athina axis with uneven ones FFT takes them all as the first and
  prints a note. Two small differences
  remain on purpose: ``WaveStats`` on a complex wave of N points sets
  ``V_endRow`` to N − 1, where Igor gives 2·(N − 1); and the Kaiser-Bessel
  windows use an exact Bessel function, about 1e-8 from Igor's.
* ``MatrixOp`` has Igor's operators and the functions listed in
  :doc:`console_guide`; others (FFT, convolution, quaternions, bitwise and
  number types, …) are missing. Operators of the same precedence group from
  left to right, as in arithmetic (``a - b - c`` is ``(a - b) - c``). Its
  result is complex where the expression is, and takes the scaling of a wave of
  the same size in the expression (Igor's has none), but not of one that the
  expression transposes, rotates, cuts or multiplies as a matrix. A wave that
  exists already is overwritten only with ``/O``, as in Igor.
* An axis may be uneven, such as photon energies with fine steps at the edge.
  ``DeletePoints``, ``InsertPoints`` and ``Redimension`` leave every point that
  stays its own value there; points added at an end go on with the step beside
  them, and points put between two share the gap. ``CopyScales`` copies the
  values to a wave of the same size. An even axis keeps its start and step, as
  in Igor.
* ``Differentiate`` and ``Integrate`` work along rows by default (Igor's
  default for 1D waves; ``/DIM=-1`` takes the whole wave as 1D); ``Smooth``
  treats a multidimensional wave as 1D
  unless ``/DIM`` is given, as in Igor.
* ``Differentiate``, ``Integrate``, ``Unwrap`` and ``Smooth/S`` of an integer
  wave, and ``MatrixFilter`` with sharpen, point or FindEdges, make it single
  precision: their values go beyond those of the wave. The other filters and
  ``Smooth`` keep the type and round.
* In ``Duplicate/R=[][1]`` and ``WaveStats/RMD=[][][2]`` a number alone is that
  one row, column or layer; ``[1,*]`` goes on to the last.
* Variables belong to the console session, not to a data folder.

Scripting API
-------------

The scripting API exposes a controlled view of the current experiment through
:class:`pyathina.scripting.PyAthinaSession`.

.. code-block:: python

   source = session.get("root/source")
   result = session.apply(
       "bin",
       "root/source",
       name="source binned",
       z=1,
       y=2,
       x=2,
   )

``session.get`` returns a defensive xarray copy by default. Mutating that copy
does not silently alter the experiment. New data enter the experiment through
``session.add`` or ``session.apply``, which record structured provenance. A
dataset holds numbers: a curve over dates or with text is refused; give times as
seconds, ``(t - t[0]) / np.timedelta64(1, "s")``. Masked points of a numpy
masked array become NaN. ``session.replace("root/source", data)`` gives a dataset
other values. Pixels, factors and layers are whole numbers, others are refused;
``indices=np.flatnonzero(energy > 706)`` takes the layers where a condition holds.
``average`` leaves out layers without any value, as **Average stack** does.

Available surfaces
------------------

Embedded console
   Opened with **Window > Scripts > Python Console** and connected to the live experiment.

Jupyter kernel
   Exposes the same live session when the optional Jupyter dependencies are
   installed (``pip install "pyathina[jupyter]"``): **Window > Scripts > Jupyter Kernel >
   Start Jupyter kernel** copies the command that connects to it. **Stop
   Jupyter kernel** ends it, after the command it is running, if any; it can be
   started again. athina asks before quitting while a cell is running, and
   before another experiment opens: the cell goes on with that one.

   The datasets of the current data folder and the console's commands are there
   by name (``w1.mean()``, ``Smooth(w1, 5)``, ``ls()``), each wave as a copy.
   What a notebook assigns or changes (``w1[0] = 0``) stays its own:
   ``session.add(b, name="b")`` makes a dataset of it. The commands work on
   the experiment, as in the console: ``KillWaves(w1)`` removes the dataset, and
   ``Undo()`` in the notebook brings it back. Without brackets ``ls``, ``cd raw``
   and ``mkdir raw`` are Jupyter's own in a notebook, about the disk, and deleting
   files there does not ask. Your macros, and ``Run``,
   do not work in a notebook.

Command-line interface
   Creates, imports, lists, inspects, and processes file-backed experiments
   without launching Qt:

   .. code-block:: console

      python -m pyathina cli new experiment.h5
      python -m pyathina cli import experiment.h5 image.npy --name image
      python -m pyathina cli list experiment.h5
      python -m pyathina cli apply experiment.h5 bin image \
          --name image_binned --param z=1 --param y=2 --param x=2
      python -m pyathina cli info experiment.h5 image_binned

   ``python -m pyathina cli operations`` lists the operations, and
   ``--help`` after a command its options. A dataset is given by its name,
   its path in the Data Browser or its identifier; an imported file is named
   after the file (``image.npy``) unless ``--name`` gives another name (of
   several files, the second is ``name_0``, the third ``name_1``). ``apply
   --output new.h5`` leaves ``experiment.h5`` as it is and writes a new
   experiment; a file that exists already is refused.

Headless alignment
   ``python -m pyathina.batch_align`` aligns a stack without the GUI, on a
   computing cluster for instance, using every CPU it may unless
   ``--workers`` says how many:

   .. code-block:: console

      python -m pyathina.batch_align input.h5 aligned_stack.tif \
          --dataset-path /root/entry/instrument/tvips/data \
          --method phase_correlation --auto-roi --auto-roi-count 5 \
          --reference-mode frame_to_frame_cumulative

   ``--method`` is ``correlation``, ``phase_correlation``,
   ``image_registration`` or ``feature_registration``. ``--auto-roi`` lets
   athina choose several regions rich in features and combine their shifts
   (with ``correlation`` or ``phase_correlation`` only; the registrations take
   one region); ``--allow-rotation``, ``--allow-scale`` and ``--allow-skew`` go
   with a registration;
   ``--roi X Y W H`` gives one region, in pixels. ``--dtype uint16`` keeps the
   stack in 16-bit whole numbers; a type that cannot hold the values of the file
   (negative ones, or more than 65535) is refused, and so is a ``--cval`` for the
   border that it cannot hold; fractions that it drops are told. ``--help`` lists every option.
