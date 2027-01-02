File formats
============

Every kind of file athina reads, at a glance. Open data files from the
**Import** window (**File > Import > Import Window…**, ⇧⌘I, or the Data
Browser's **Import** button) or by dragging them onto the Data Browser
(:doc:`basics/importing`), and experiments with **File > Open
Experiment…**. **File > Import > Supported Files…** and **All formats** in
the Import window open this page. The sections below say more about each.

.. athina-formats::

athina experiment HDF5
------------------------

The native project format stores folder hierarchy, datasets, coordinate
arrays, xarray attributes, backups, profiles, notes, notebooks, and
experiment metadata. See :mod:`pyathina.project_io`. A folder's note is a
``note`` attribute on its group under ``/folders``.

athina opens experiments saved by any earlier version. From 1.9 on, files
name themselves ``athina experiment`` (earlier: ``pyAthina experiment``),
so versions before 1.9 do not open them.

A project that holds 4D data (a chunk axis ``t``) is written as format
version 3; other projects are version 2. The chunk shown is saved with each
4D dataset.

.. _nexus-in-experiments:

Experiments in other programs (NeXus)
-------------------------------------

Every experiment you save is also a general `NeXus <https://www.nexusformat.org>`_
file. Programs that read NeXus find your folders and datasets in the group
``/entry``, under their names:

* **Images, stacks and curves** with their axes, units and labels. The values
  are links to athina's own, so the file grows by only about 10 to 40 kB for
  each dataset, and by 5 to 8 kB for each step of its history. It grows more
  with values for each layer of a long stack (up to
  some MB for thousands of layers) and with pictures in notebooks, which are
  stored a second time.
* **history** of a dataset: its steps in order, with their settings, and with
  version and date where the step has them. Of a curve, new scaling, typed
  values and an energy calibration are there by their names only. **metadata**: what is known of the
  measurement. **original**: the values before the first change, when they
  differ.
* **Notes** of datasets and folders, and **notebooks** with their pictures.
* **start_time**: of the earliest dataset whose file says when it was measured.

NeXus names have only the letters A to Z, digits, ``_`` and ``.``, and 63
characters at most: ``Fe plus (1)`` is in ``Fe_plus_1``, ``Fe+`` in ``Fe_plus``
and ``Fe-`` in ``Fe_minus``. A longer name loses its middle, and when two names
become the same, one gets a number at its end: not the one that is a NeXus name
already, and of a folder and a dataset with the same name the dataset. So does a
name that NeXus uses itself: a dataset ``title`` is in ``title_2``. The exact
name is always in ``title``; for metadata and settings it is in ``long_name``
where it differs, for a notebook in ``description`` and for a picture in
``file_name``. The checker ``nxcheck`` (of the Python package ``nexusformat``) is
stricter than NeXus: it calls a name invalid that has a ``.`` in it or begins with a
digit, such as ``001_Fe.tif``. NeXus allows both, and other programs read them.

In `silx <https://www.silx.org>`_, open the file with ``silx view
experiment.h5`` and click a dataset below ``entry``. In Python:

.. code-block:: python

   import h5py

   with h5py.File("experiment.h5", "r") as file:      # "r": for reading only
       data = file["entry/XPS/Au_4f"]      # folder XPS, dataset Au 4f
       name = data["title"][()].decode()   # "Au 4f"
       counts = data["data"][()]
       axis = data.attrs["axes"][0]        # the name of its x axis
       energy = data[axis][()]
       unit = data[axis].attrs["units"]    # "eV"

Not in ``/entry``:

* A definition for one technique, such as ``NXxps`` or ``NXxas``. These ask for
  what athina does not know, such as the source or the monochromator, and it
  does not guess.
* Drawings, figures, saved graphs and windows. They are in athina's own part of
  the file.
* Very long metadata, such as a map of labels. They are in athina's own part
  too.

.. warning::

   Open the file for reading only, or work on a copy. The values and axes in
   ``/entry`` are the experiment's own: a program that writes to them changes
   your data in athina too, and the original of a dataset you have not
   processed, and no step in the history tells of it.

On Windows a file that is open in another program cannot be replaced: close the
experiment in silx before you save it in athina.

athina reads only its own part, and each **Save** writes ``/entry`` anew. The
copies of **Autosave** have no ``/entry``, and neither has an experiment saved
on a disk with too little room for it: free some space and save again.

.. _nexus-files:

NeXus files of beamlines and laboratories
-----------------------------------------

**Load** takes what a NeXus file calls its data (its ``NXdata`` groups), the one
the file names as its default first. This works with definitions such as
``NXxps``, ``NXmpes``, ``NXxas`` and ``NXstxm``, without any, and with older
files, whatever the ending: ``.nxs``, ``.h5`` or ``.hdf5``.

* **Spectra** become 1D datasets with their energy axis, ready for
  :doc:`peak fitting <how_to_peak_fitting>`. Errors come as a dataset of their own, ``…_errors``.
  Of a scan that was stopped or still runs, only the points that are in the file are taken,
  and the status bar says how many. (Where the file keeps many points in one piece, HDF5
  cannot tell those that were not measured yet: they are zeros.)
* **Images and stacks** have their axes and units. Of a stack with its energies
  along another dimension, as ``NXmpes_arpes`` has (angle, angle, energy), the
  layers become the energies, and ``Load`` in the console or a macro says so.
  A single image over angle and energy stays an image.
* **Metadata**: the photon energy, the work function, the start time, the sample
  and the instrument, where the file gives them, and all single values of the
  same entry. An energy without a unit is not used as one, and none is taken
  where two monochromators or analysers of an entry give different values, or
  where the file lists the lines of one source with their weights. The light
  of a beam that pumps, by its own name or that of a group around it, is never the
  photon energy.
  Images taken at one energy, a file each, become a stack with numbered layers;
  the energy stays in its metadata.
* **Files joined into one stack** (a scan of the :doc:`scan list <scan_list>`, **Load ID**) give one image or stack
  each, the default of the file. The status bar says how many more there were: **Load** opens them.
* **Everything else** in the file (raw detector images, fits): **Browse…** has it
  in the folder **Other arrays**. The status bar says how many there are.
  When a scan was added to the file meanwhile, the rows of its window still bring
  their data; the status bar says how many of them are no longer in the file.
* **Axes the file names** are taken as it names them, also when they give the edges
  of the bins (one value more). One that does not fit the data is numbered instead,
  and the status bar says why. In older files the marks ``axis=1``, ``2`` … count
  the dimensions from the first or from the last: the lengths tell which. Where both
  fit, as for a square image, the axes are numbered.
* **Axes the file does not name** are numbered, unless one list beside the data leaves
  no doubt. It has as many values as the dimension has points, and no other
  dimension is as long, or one point shorter. Its values only rise or only fall.
  And it is the only one with the name of an energy (``energy``, ``photon_energy``,
  ``hv`` …), or the only list that fits, with a name such as ``x``, ``angle``,
  ``delay`` or ``time``. Lists with one value throughout do not count. Beside a link
  that leads nowhere, or into a file that is not there, no list is taken: the axis
  could be behind it.
* **The status bar names the lists that were left out.** Choose the axes of images
  yourself with an :doc:`HDF5 import profile <basics/hdf5_profiles>`. Or name them in
  the file, one for each dimension; this works for spectra too. With h5py, for the
  ``NXdata`` group ``data``: ``data.attrs["axes"] = ["energy"]``.
* Points at the end of a spectrum that were never written, because the scan was
  stopped, are left out and counted in the status bar.
* Errors with more or fewer values than their signal, as when a scan was stopped between the
  two, have the same axis from the first point on, and the status bar says so.
* An offset or a scaling factor that the file names and has no value for is not
  applied: the values stay as they are in the file, an axis is numbered, and the
  status bar says so.
* One array with two axes in the file, as counts over the kinetic and over the binding
  energy, gives a dataset for each.
* Single points of a map, and data of more than four dimensions, are not
  imported.
* An :doc:`HDF5 import profile <basics/hdf5_profiles>` that is active decides
  instead. A file without ``NXdata`` opens like any HDF5 file.
* A file can link to others, and those to others again. One that is online only is
  not read: download it first, and load again.

Imported image formats
----------------------

``.dat``
   Elmitec/UView images and stacks with calibrated axes and instrument
   metadata.
   The scale comes from the field of view. When the images of one file have
   different ones, or are not square (the file does not say which side the
   field of view belongs to), x and y are in pixels and the status bar says
   so. The layers
   are at the start voltage, or at the photon energy when that was scanned at
   one start voltage. Values read back within 0.02 V count as one; where nothing
   was scanned the layers are numbered.

``.nxs``
   NeXus files: see :ref:`nexus-files`.

``.h5``, ``.hdf5``, ``.hdf``
   NeXus files too (:ref:`nexus-files`). Of other files, the
   numeric two- to four-dimensional datasets; a 4D dataset is
   ``(t, z, y, x)``, one stack per chunk. An HDF5 import profile can map a
   ``t`` axis like the others. Loading a file without choosing a dataset
   opens its largest stack, else its largest 4D dataset, else its largest
   image. Datasets in other files that the file links to (a beamline's
   master file) open like its own, when they are where the links say; the
   status bar names files that are not. Images that were never written, in
   the file of a scan that was stopped or still runs, or in the files it takes
   its images from, are left out at the end of a stack and counted in the status
   bar; between others they are zeros. Images of which only a part was written
   are loaded and counted too.
   An athina experiment opens in Browse Experiment, to drag its datasets
   from.

   Complex datasets, such as the object and probe of a PtyPy
   reconstruction (``.ptyr``), open as complex datasets (complex64): their
   image windows choose what to show (:ref:`complex-data`). A PtyPy file
   opens its object.

   A raw SoftiMAX ptychography scan (``ptycho_<nr>.hdf5``, NXstxm, with its
   Eiger frames in ``ptycho_<nr>_eiger.hdf5`` beside it) opens as its
   **transmission map**: the total counts of each frame at the point's
   measured position (``counter0/sample_x_path`` and ``sample_y_path``),
   interpolated linearly onto a regular grid in µm whose pixel is the
   points' mean spacing, √(scanned area / number of points). Points at exactly
   the same position count as one, with their mean. Pixels outside
   the scanned area are NaN. Pixels at the detector type's largest value
   (marked invalid) are left out of the counts. A point is left out, and the status
   bar says how many were and why, when its frame was not written whole or is in a file that
   is not there, when no pixel of it is valid, or when it has no position. The layer is at the scan's
   energy (eV); the positions and counts of the points are kept in the
   metadata (``ptycho_point_x_um``, ``ptycho_point_y_um``,
   ``ptycho_point_counts``). When the file names other units (nm, keV, ms), they are
   converted; for one that athina does not know, the status bar says how it was taken. A dataset chosen by path still opens as
   itself.

``.hdr``
   STXM scans in the STXM_Control format (SoftiMAX, as at ALS and CLS): the
   header ``<name>.hdr`` with its images ``<name>_a.xim`` (an image or focus
   scan) or ``<name>_a000.xim``, ``<name>_a001.xim``… (an energy stack, one
   image per energy), beside it. x and y are the header's axis points (Sample
   X and Sample Y in µm); each row of an image is one Sample Y point, in the
   order scanned, so y grows down the image as in every athina window. The
   layers are at the header's energies
   in eV; a stack that was stopped loads the images recorded, one that still
   runs those that are whole, and the status bar names an image that is
   missing between others. Values are the counts as recorded. Of a scan with
   several detector channels the first (``_a``) is loaded, and the status bar
   names the others. The scan type, channel, dwell time, the energy, ring
   current and time of each image, and the whole header are kept in the
   metadata. Load the ``.hdr`` file, or the folder that holds a stack; scans
   of several regions are not read.

``.h5xp``
   Igor Pro HDF5 experiments. 1D waves become profiles, waves of two to four
   dimensions image datasets. They retain scaling, labels, units, notes, and
   available HDF5 attributes. Complex waves, which Igor writes
   with twice the rows (the real and imaginary parts of each value one after
   the other, marked ``IGORComplexWave``), open complex. Text and empty waves
   are left out and counted, as for ``.pxp``.

``.pxp``
   Igor Pro packed experiments, browsed with their data folders. 1D waves
   become profiles; waves of two to four dimensions become image datasets
   (Igor's chunks become ``t``). Scaling, units, dimension labels, wave
   notes and long wave names (Igor Pro 8 and later) are kept. Complex waves
   stay complex (:ref:`complex-data`, :ref:`complex-curves`). Text and
   empty waves are left out: the status bar counts them and the browsed
   experiment's ``igor_skipped_waves`` metadata lists them. Variables,
   procedures, notebooks and the history are not read. Experiments from
   older Igor versions and from PowerPC Macs open too, and so do the large
   waves (from about 100 MB) that Igor Pro 9 keeps in records of their own.

``.tif``, ``.tiff``
   Single images and stacks (each page a layer, each channel of an ImageJ
   stack too, and each value of a pixel that holds several and no color), and hyperstacks with time frames and slices (ImageJ
   ``TZYX``) as 4D data. Pages of another size or type than the first are
   left out; the status bar counts them. Of a file that is cut off (a copy
   that stopped, a scan still being written), the whole images load, and the
   status bar says how many there are. Four-dimensional files
   without a time axis (slices and channels, for example) are not opened.
   Files compressed with Deflate or LZW open too. Color images
   become gray (see `Color pictures`_). Exporting a 4D dataset as TIFF
   writes all chunks (axes ``TZYX``). TIFF holds real values, so a complex
   dataset exports the part its window shows (:ref:`complex-data`).

``.png``, ``.jpg``, ``.jpeg``, ``.gif``
   Pictures. The frames of an animated GIF or PNG become the layers of one
   stack; a JPEG file gives one image (a camera's second, preview frame is
   left out). 16-bit PNG files keep all 16 bits (of an animated one in color or with
   transparency only the upper 8 can be read; athina says so). A picture is turned as its
   EXIF orientation says, as image viewers show it.

``.npy``
   NumPy arrays normalized to the canonical ``(z, y, x)`` representation, or
   ``(t, z, y, x)`` for 4D arrays. Complex arrays stay complex
   (:ref:`complex-data`).

``.ibw``
   Igor binary waves of two to four dimensions; Igor's chunks become ``t``.
   Complex waves stay complex: complex64 images and complex128 curves
   (complex integer waves too). Waves of 64-bit integers are not read: make
   them double precision in Igor first (``Redimension/D``).

.. _text-spectra:

Spectra in text files
---------------------

``.txt``, ``.csv``, ``.tsv``, ``.asc``, ``.xas``, ``.xmu``, ``.nor``,
``.ref``, and ``.dat`` files of text (an Elmitec image starts with
``UKSOFT2001``; anything else is read as text). **Load** and drag and drop
make a 1D dataset of each spectrum, as an Igor wave's (kind **Text
spectrum**), named after the file, or ``<file>_<column>`` when it holds
several (columns ``µ+`` and ``µ-`` as ``<file>_µ_plus`` and
``<file>_µ_minus``). They are columns of numbers:

* The **first column is x** (an energy, say); every other column is a
  spectrum over it. A file of one column is a spectrum over its point
  numbers (0, 1, 2…).
* The **separator** is a tab, a semicolon, a comma or spaces: the one that
  reads the most rows. A **decimal comma** (``1,5``) is read too, in a
  comma-separated file when it is in quotes. Lines like ``0,95`` can be one
  number or two: where no line of names tells, and the numbers before the
  commas do not run one way as an x does, they are one if those are all the
  same or a line like ``1,02`` is there (02 is no number of its own), else two.
  The status bar says how they were read. An empty cell is NaN; a row
  without x is left out, and so are first and last columns without any value
  (a sheet whose column A is empty). The numbers keep the file's order.
* **Thousands** may be apart, as spreadsheets show them: ``1 600``,
  ``1.600,5`` or, in quotes, ``"1,600.5"``. Whether ``1.600`` is 1600 or 1.6
  follows from the other numbers of its column: with ``889`` or ``1.234,5``
  in it, it is 1600. Where they do not tell, the point or the comma is the
  decimal sign, as in ``700.100``, the text of an instrument, beside
  ``1,95E-9``; only in quotes in a comma-separated file without any other
  decimal comma, ``"1,600"`` is 1600. The status bar says how such a number
  was read when others decided it, or when points and commas leave a doubt.
* The **numbers** are the longest run of rows with the same number of
  columns; blank lines inside it are skipped. Lines above it (titles,
  comments starting with ``#``, ``%``, ``!`` or ``//``) are kept in the
  dataset's record. Other runs of numbers (several regions in one file)
  are left out, and the status bar says how many. A line with a cell that
  is no number (``#DIV/0!``, ``--``), or with one missing, ends a run; the
  status bar names such lines, and single lines they cut off.
* The **line just above the numbers** names the columns when it has a name
  for each: ``Energy (eV),TEY,FY`` or Athena's ``# energy norm nbkg``.
  Units in brackets (``Energy (eV)``, ``Energy [eV]``) or after a slash
  (``BE/eV``, known units only: ``I/I0`` stays a name) become the axis's
  units. Without names, the columns are x and y (y1, y2… for several).
  athina guesses no units a file does not give.
* A **last line without an end** may be cut off within its last number (a
  file still being written, a copy that stopped): the status bar says so.
* **athina's own text export** (:ref:`export-profiles`) comes back with its values, names
  and units: with metadata, a file of one dataset without the rules above. In a file
  with x and y for each dataset every spectrum has its own x. athina knows such a file by
  its names: ``Fe: Energy (eV)``, ``Fe (counts)``, ``Co: Energy (eV)``, ``Co (counts)``.

Each dataset records the file, its column, the separator and the header
lines (``text_spectrum`` in its metadata). Spectra are no images: **Load as
stack**, or a drop imported as one stack, loads each spectrum as a dataset
of its own, and the images among the files make the stack. A text file that
holds no spectrum (notes beside the data, say) is named in the status bar,
and the other files load. The STXM reference fit and the Spectral PCA's I₀
read the first two numbers of each line of such files.

.. _import-table:

Import a table
--------------

Where **Load** does not read a text file as you want it, say yourself what is what:
**File > Import > Table…**. It is for CSV files and other text files with columns, and
for JSON files. Excel files are not read: save the sheet as CSV first.

1. **Choose Files…**, one or several. The window shows the first 200 lines of the first
   file as they stand, with their numbers at the left, and the settings as athina found
   them. What is grey is not read.
2. Correct the settings where they are wrong. The table follows at once.

   * **Columns apart by**: tab, comma, semicolon or blanks (one or more).
   * **Decimal sign**: point or comma. *Found* means that the numbers of each column
     tell, as for **Load**. Choose one, and it decides for all: with a comma, ``1.600``
     is 1600.
   * **Names in line** and **Numbers from line**, counted from 1 as in an editor; 0 means
     no names. A click on the number of a line sets them too: **Names in this line**,
     **Numbers from this line**.

3. In the row **Use as**, choose what each column is: **X** (one at most), **Y** or
   **Leave out**. Columns without numbers are left out from the start.
4. **Load as**:

   * **Curves, Y over X**: a curve for each Y. Lines without an x are left out. Without
     an X, the curves are over the point number (0, 1, 2…).
   * **Single waves**: a curve over the point number for each column, X included. Put them
     together later with **Plot Y vs X** (:ref:`plot-y-vs-x`).
   * **One image of all the numbers**: each line a row of pixels, the first at the top;
     each column that is not left out a column of pixels.

5. The line at the bottom says what will come. **Import** puts it into the current folder.

**Names.** The datasets are called ``<name>_<column>``, or ``<name>`` when one comes.
**Name** is the file's name at first; several files keep their own. The columns have the
names in the header of the table, from the line of the names, with units in brackets as
``Field (mT)``. Double-click a name to type another one. It stays until you choose
another line of names.

**What is no number** (``--``, ``n/a``, a word) becomes NaN, an empty point; the status bar
says how many, and in which lines. A row without values (``,,``) is a row of empty points.
In files with tabs, semicolons or commas, a cell in quotes can hold separators and line
breaks: it is one text, and its lines are no rows. Empty lines, lines that start with ``#``,
``%``, ``!`` or ``//``, and text below the last number are skipped. Dates and times are not read as numbers.

**Numbers from line** decides where the table begins. athina looks for the longest run of
lines that belong together, so a comment or a word in the middle of a table can make it begin
below that. When whole lines of numbers stand above the first line, the status bar says how
many: set **Numbers from line**, or ``first`` in the console, to have them too.

**Several files** are all read with the same settings, lines and columns. One that does not
fit is named in the status bar, and the others load. So is one whose header is shorter, with
the numbers that then stand above the first line.

**JSON.** Three shapes are read, also deeper inside objects:

.. code-block:: json

   {"energy": [700, 701, 702], "signal": [1.2, 1.5, 1.4]}
   [{"energy": 700, "signal": 1.2}, {"energy": 701, "signal": 1.5}]
   [[700, 1.2], [701, 1.5]]

When a file holds several tables (lists of other lengths, several objects), **Table** lists
them by their place in the file, such as ``scan/data``. ``null``, ``true`` and text are NaN.
Single numbers beside the lists, such as ``"temperature": 300``, go into the metadata of the
datasets (``file_numbers``).

Each dataset records the file, the settings and the lines above the numbers
(``text_spectrum`` in its metadata). In the console and in macros, ``LoadTable`` reads the
same (:ref:`load-table`).

Color pictures
---------------

athina keeps one value per pixel. Color TIFF, PNG, JPEG and GIF images
become gray when they load: Rec. 709 luminance (0.2126 R + 0.7152 G +
0.0722 B; of CMYK, of the colors that its inks give), with transparency
ignored. The dataset's metadata says so
(``source_color_mode``, such as ``RGB`` or ``palette``, and
``color_conversion``). A gray picture saved in color, with equal channels,
keeps its values exactly; a PNG, JPEG or GIF one has no such metadata.
Three or four images that a Python script saved in one TIFF file with
``tifffile`` are layers, though the file calls them red, green and blue.

Igor axis conversion
--------------------

Igor stores each dimension as a start and delta. athina computes the final
coordinate as:

.. math::

   stop = start + (N - 1) \times delta

and converts Igor ``(x, y[, z[, t]])`` arrays to athina ``([t,] z, y, x)``
arrays.

Large 4D files (1 GB or more) are read on demand; see the data model.
