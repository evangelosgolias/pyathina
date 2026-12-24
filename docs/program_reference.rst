Program reference
=================

Use these pages when you need individual control descriptions, calculation
conventions, metadata fields, or file-format details. For the everyday workflow,
start with :doc:`getting_started` and :doc:`user_guide`.

.. toctree::
   :maxdepth: 2

   how_to_operations
   how_to_display_export
   how_to_profiles
   how_to_xmcd_domains
   how_to_xmld_map
   how_to_magnetization_map
   how_to_spectral_pca
   how_to_band_maps
   how_to_rgb_composite
   how_to_stxm
   how_to_peak_fitting
   how_to_sum_rules
   data_model
   provenance
   xps_reference
   scripting
   console_guide
   file_formats
   ELMITEC_DAT_FORMAT

Install from source
--------------------

From the source checkout:

.. code-block:: console

   python -m venv .venv
   .venv/bin/pip install -r requirements.txt
   .venv/bin/python -m pyathina

On Windows, use the executables under ``.venv\Scripts`` instead of
``.venv/bin``. To build the standalone app, see :doc:`standalone_app`.

Build this manual
------------------

.. code-block:: console

   .venv/bin/pip install -r requirements-docs.txt
   .venv/bin/sphinx-build -W -b html docs docs/_build/html

Open ``docs/_build/html/index.html`` to read the result. GitHub builds the
same Sphinx sources for every push to ``main`` and publishes them at
https://evangelosgolias.github.io/pyathina/ (``.github/workflows/manual.yml``;
the repository's **Settings > Pages** has **GitHub Actions** as the source);
Read the Docs uses ``.readthedocs.yaml``.
