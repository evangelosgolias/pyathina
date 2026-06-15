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
