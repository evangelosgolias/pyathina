Python scripting
================

Wave console (Igor style)
-------------------------

**Utilities > Scripting > Python console**, or the console icon next to
**Import** in the Data Browser (click again to close it), works like Igor's
command line:
every dataset in the current Data Browser folder is a *wave* you can use by
name, and assignments are stored in the experiment.

.. code-block:: python

   ls                              # waves and folders here
   xmcd = (cp - cm) / (cp + cm)    # new wave in the current folder
   w1 *= 2                         # changes w1 itself
   w1[0] = 0                       # first layer set to zero
   w1 = 0                          # every point of w1 set to zero
   Smooth w1, 5                    # command syntax: smooths w1 in place
   w2 = Bin(w1, 2)                 # call syntax: w1 unchanged, w2 created
   Display xmcd
   Undo                            # reverts the last command

Rules:

* **Names.** Waves are looked up in the current folder, ignoring case.
  Names that are not valid Python get an alias (``source [bin]`` becomes
  ``source_bin``; ``ls`` shows the aliases). ``W("root:other:name")`` reaches
  any wave by name or path. ``cd sub``, ``cd ..``, ``cd root:sample`` and
  ``pwd`` move around the folders.
* **Storing.** Assigning array data to a name stores it as a wave: an
  existing wave of that name is overwritten in place (images stay images,
  profiles stay profiles), otherwise a new wave is created. Assigning a
  number to an existing wave fills it. Names starting with ``_`` stay plain
  Python variables (``_tmp = w1 * 0``), as do numbers, strings and
  functions.
* **Arithmetic** is point by point, as in Igor, even when two waves have
  different axis values. The result keeps the axes and metadata of the first
  wave of the same shape. Numpy works on waves (``np.log(w1)``,
  ``np.mean(w1)``), and ``w1.xr`` gives the xarray data for anything else
  (``w1.mean("z")``, ``w1.sel(z=705, method="nearest")``).
* **Command syntax.** A line starting with a command name, such as
  ``Display w1, w2`` or ``Duplicate w1, w1_copy``, is rewritten as a call.
  For transformations (``Smooth``, ``Bin``, ``Crop``, ``Resample``,
  ``Average``, ``Reverse``, ``SelectLayers``, ``RemoveLayers``,
  ``RotateAxes``, ``Edges``) command syntax writes the result back into the
  wave, while call syntax returns a new wave. Igor flags such as ``/O`` are
  not supported.
* **Undo** reverts the last command that changed, created, renamed or killed
  waves (up to 10 commands back).
* **History.** Every stored wave records the command text and its source
  waves in its provenance.

Type ``Commands`` for the full list. ``session``, ``data``, ``np`` and
``xr`` remain available for the scripting API below.

Scripting API
-------------

The scripting API exposes a controlled view of the current experiment through
:class:`pyAthina.scripting.PyAthinaSession`.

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
``session.add`` or ``session.apply``, which record structured provenance.

Available surfaces
------------------

Embedded console
   Opened from Utilities > Scripting and connected to the live experiment.

Jupyter kernel
   Exposes the same live session when the optional Jupyter dependencies are
   installed.

Command-line interface
   Creates, imports, lists, inspects, and processes file-backed experiments
   without launching Qt.
