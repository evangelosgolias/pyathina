Getting started
===============

Installation
------------

Create a virtual environment and install the application dependencies:

.. code-block:: console

   python -m venv .venv
   .venv/bin/pip install -r requirements.txt

Launch the desktop application with:

.. code-block:: console

   .venv/bin/python -m pyAthina

Documentation build
-------------------

Install the documentation dependencies and build the HTML documentation:

.. code-block:: console

   .venv/bin/pip install -r requirements-docs.txt
   .venv/bin/sphinx-build -W -b html docs docs/_build/html

Read the Docs uses :file:`.readthedocs.yaml` and performs the same strict
warning-checked Sphinx build.

Primary workflow
----------------

1. Create or open an experiment.
2. Load images, stacks, profiles, or browsable external experiment data.
3. Display a dataset and apply operations through the Operations Panel.
4. Inspect the generated dataset metadata and processing history.
5. Save the experiment as pyAthina HDF5, preserving datasets, coordinates,
   notebooks, notes, and provenance metadata.

Common first tasks
------------------

The most-used desktop workflows are documented as short how-to guides:

* :doc:`how_to_display_export` covers contrast, histogram visibility,
  rendered image export, value export, linked views, and RGB/grayscale
  conversion.
* :doc:`how_to_operations` explains the main UI elements and summarizes the
  Operations Panel controls.
* :doc:`how_to_profiles` covers rectangular and non-rectangular ROIs,
  z-profiles, line profiles, plane profiles, and distance measurements.
* :doc:`how_to_xmcd_domains` covers interactive XMCD, sum display, experimental
  affine warping, and domain polar plots.

Recent experiments
------------------

pyAthina remembers recently opened pyAthina ``.h5`` experiments. Use
``File > Open Recent .h5 experiment`` to reopen one without browsing the file
system. The list is limited to the most recent entries and is updated when an
experiment is opened or saved.
