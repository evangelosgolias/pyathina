Python scripting
================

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
