File formats
============

pyAthina experiment HDF5
------------------------

The native project format stores folder hierarchy, datasets, coordinate
arrays, xarray attributes, backups, profiles, notes, notebooks, and
experiment metadata. See :mod:`pyAthina.project_io`.

Imported image formats
----------------------

``.dat``
   Elmitec/UView images and stacks with calibrated axes and instrument
   metadata.

``.h5``, ``.hdf5``, ``.hdf``
   Numeric two- or three-dimensional HDF5 datasets.

``.h5xp``
   Igor Pro HDF5 experiments. Numeric waves retain scaling, labels, units,
   notes, and available HDF5 attributes.

``.tif``, ``.tiff``
   Single images and stacks.

``.npy``
   NumPy arrays normalized to the canonical ``(z, y, x)`` representation.

Igor axis conversion
--------------------

Igor stores each dimension as a start and delta. pyAthina computes the final
coordinate as:

.. math::

   stop = start + (N - 1) \times delta

and converts Igor ``(x, y[, z])`` arrays to pyAthina ``(z, y, x)`` arrays.
