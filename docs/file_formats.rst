File formats
============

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

``.h5``, ``.hdf5``, ``.hdf``
   Numeric two- to four-dimensional HDF5 datasets; a 4D dataset is
   ``(t, z, y, x)``, one stack per chunk. An HDF5 import profile can map a
   ``t`` axis like the others. Loading a file without choosing a dataset
   opens its largest stack, else its largest 4D dataset, else its largest
   image.

``.h5xp``
   Igor Pro HDF5 experiments. Numeric waves retain scaling, labels, units,
   notes, and available HDF5 attributes.

``.pxp``
   Igor Pro packed experiments, browsed with their data folders. 1D waves
   become profiles; waves of two to four dimensions become image datasets
   (Igor's chunks become ``t``). Scaling, units, dimension labels, wave
   notes and long wave names (Igor Pro 8 and later) are kept. Text, complex
   and empty waves are left out: the status bar counts them and the browsed
   experiment's ``igor_skipped_waves`` metadata lists them. Variables,
   procedures, notebooks and the history are not read. Experiments from
   older Igor versions and from PowerPC Macs open too.

``.tif``, ``.tiff``
   Single images and stacks, and hyperstacks with time frames and slices
   (ImageJ ``TZYX``) as 4D data. Four-dimensional files without a time axis
   (channels, for example) are not opened. Exporting a 4D dataset as TIFF
   writes all chunks (axes ``TZYX``).

``.npy``
   NumPy arrays normalized to the canonical ``(z, y, x)`` representation, or
   ``(t, z, y, x)`` for 4D arrays.

``.ibw``
   Igor binary waves of two to four dimensions; Igor's chunks become ``t``.

Igor axis conversion
--------------------

Igor stores each dimension as a start and delta. athina computes the final
coordinate as:

.. math::

   stop = start + (N - 1) \times delta

and converts Igor ``(x, y[, z[, t]])`` arrays to athina ``([t,] z, y, x)``
arrays.

Large 4D files (1 GB or more) are read on demand; see the data model.
