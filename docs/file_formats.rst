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

Imported image formats
----------------------

``.dat``
   Elmitec/UView images and stacks with calibrated axes and instrument
   metadata.
   The scale comes from the field of view; when the images of one file have
   different ones, x and y are in pixels and the status bar says so. The layers
   are at the start voltage, or at the photon energy when that was scanned at
   one start voltage. Values read back within 0.02 V count as one; where nothing
   was scanned the layers are numbered.

``.nxs``
   NeXus files are HDF5 files and open as such; an HDF import profile
   (:doc:`basics/hdf5_profiles`) maps a beamline's NeXus layout.

``.h5``, ``.hdf5``, ``.hdf``
   Numeric two- to four-dimensional HDF5 datasets; a 4D dataset is
   ``(t, z, y, x)``, one stack per chunk. An HDF5 import profile can map a
   ``t`` axis like the others. Loading a file without choosing a dataset
   opens its largest stack, else its largest 4D dataset, else its largest
   image. Datasets in other files that the file links to (a beamline's
   master file) open like its own, when they are where the links say; the
   status bar names files that are not. Images that were never written, in
   the file of a scan that was stopped or still runs, are left out at the end
   of a stack and counted in the status bar; between others they are zeros.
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
   points' mean spacing, √(scanned area / number of points). Pixels outside
   the scanned area are NaN. Pixels at the detector type's largest value
   (marked invalid) are left out of the counts. The layer is at the scan's
   energy (eV); the positions and counts of the points are kept in the
   metadata (``ptycho_point_x_um``, ``ptycho_point_y_um``,
   ``ptycho_point_counts``). A dataset chosen by path still opens as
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
   missing between others. Values are the counts as recorded. The scan type, channel, dwell time, the energy, ring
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
   stack too), and hyperstacks with time frames and slices (ImageJ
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
   left out). 16-bit PNG files keep all 16 bits. A picture is turned as its
   EXIF orientation says, as image viewers show it.

``.npy``
   NumPy arrays normalized to the canonical ``(z, y, x)`` representation, or
   ``(t, z, y, x)`` for 4D arrays. Complex arrays stay complex
   (:ref:`complex-data`).

``.ibw``
   Igor binary waves of two to four dimensions; Igor's chunks become ``t``.
   Complex waves stay complex: complex64 images and complex128 curves
   (complex integer waves too).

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
  comma-separated file when it is in quotes. An empty cell is NaN; a row
  without x is left out, and so are first and last columns without any value
  (a sheet whose column A is empty). The numbers keep the file's order.
* **Thousands** may be apart, as spreadsheets show them: ``1 600``,
  ``1.600,5`` or, in quotes, ``"1,600.5"``. Whether ``1.600`` is 1600 or 1.6
  follows from the other numbers of its column: with ``889`` or ``1.234,5``
  in it, it is 1600. Where they do not tell, the point or the comma is the
  decimal sign, as in ``700.100``, the text of an instrument, beside
  ``1,95E-9``. The status bar says how such a number was read.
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
* **athina's own text export** is read as it was written: its values, names
  and units come back as they were, without the rules above.

Each dataset records the file, its column, the separator and the header
lines (``text_spectrum`` in its metadata). Spectra are no images: **Load as
stack**, or a drop imported as one stack, loads each spectrum as a dataset
of its own, and the images among the files make the stack. A text file that
holds no spectrum (notes beside the data, say) is named in the status bar,
and the other files load. The STXM reference fit and the Spectral PCA's I₀
read the first two numbers of each line of such files.

Color pictures
---------------

athina keeps one value per pixel. Color TIFF, PNG, JPEG and GIF images
become gray when they load: Rec. 709 luminance (0.2126 R + 0.7152 G +
0.0722 B), with transparency ignored. The dataset's metadata says so
(``source_color_mode``, such as ``RGB`` or ``palette``, and
``color_conversion``). A gray picture saved in color, with equal channels,
keeps its values exactly; a PNG, JPEG or GIF one has no such metadata.

Igor axis conversion
--------------------

Igor stores each dimension as a start and delta. athina computes the final
coordinate as:

.. math::

   stop = start + (N - 1) \times delta

and converts Igor ``(x, y[, z[, t]])`` arrays to athina ``([t,] z, y, x)``
arrays.

Large 4D files (1 GB or more) are read on demand; see the data model.
