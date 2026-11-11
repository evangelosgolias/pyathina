pyAthina documentation
=======================

pyAthina is a desktop and scripting environment for calibrated PEEM-style
image data. Its central design goal is traceability: a derived dataset should
retain enough metadata to identify its source, processing history, coordinate
system, and analysis geometry.

.. toctree::
   :maxdepth: 2
   :caption: User guide

   getting_started
   how_to_operations
   how_to_display_export
   how_to_profiles
   how_to_xmcd_domains
   how_to_spectral_pca
   data_model
   provenance
   xps_reference
   scripting
   file_formats
   ELMITEC_DAT_FORMAT

.. toctree::
   :maxdepth: 2
   :caption: API reference

   api/models
   api/experiment
   api/analysis
   api/image_operations
   api/io
   api/project_io
   api/scripting
   api/gui_tools
   api/xps_database
   api/xps_periodic_table
   api/xps_reference

Documentation status
--------------------

This is the first documentation pass over the current codebase. Core data,
processing, persistence, and scripting APIs are documented first. GUI classes
and individual dialogs will be added incrementally as their public contracts
stabilize.
