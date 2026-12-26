athina manual
=============

athina loads, organises, processes and measures photoemission electron
microscopy (PEEM) images, stacks and spectra — a Python successor to the
`athina <https://gitlab.com/evangelosgolias/athina>`_ package for Igor Pro.

New here? Read :doc:`getting_started` (5 minutes) and try the example
(:doc:`first_steps`), then the Basics page for what you want to do.

I want to…
----------

.. list-table::
   :widths: 45 55
   :class: task-table

   * - Try athina with data whose answers are known
     - :doc:`first_steps`
   * - Load files or a stack
     - :doc:`basics/importing`
   * - Follow my scans while I measure, with notes on each
     - :doc:`scan_list`
   * - Read my beamline's HDF5 files
     - :doc:`basics/hdf5_profiles`
   * - Organise, rename, find and save data
     - :doc:`basics/data_browser`
   * - See axes, units, history; write notes
     - :doc:`basics/metadata`
   * - Set contrast, zoom, select a region
     - :doc:`basics/image_window`
   * - Get a spectrum from an area
     - :doc:`basics/z_profile`
   * - Get intensity along a line
     - :doc:`basics/line_profile`
   * - Follow a line through every layer
     - :doc:`basics/plane_profile`
   * - See a stack along its rows, columns and layers
     - :doc:`basics/slice_viewer`
   * - Compare two images on each other, and move one onto the other
     - :ref:`overlay`
   * - Join images of neighbouring regions into one large map
     - :ref:`stitch-images`
   * - Calculate XMCD / XMLD
     - :doc:`basics/xmcd`
   * - Map which way the domains lie (XMLD)
     - :doc:`how_to_xmld_map`
   * - Map the direction of the magnetization (XMCD at several azimuths)
     - :doc:`how_to_magnetization_map`
   * - Get orbital and spin moments (XMCD sum rules)
     - :doc:`how_to_sum_rules`
   * - Work with a series of stacks (4D: time, temperature…)
     - :doc:`basics/four_d`
   * - Tidy many windows
     - :doc:`basics/spaces`
   * - Save, autosave, recover after a crash
     - :doc:`basics/saving`
   * - Free space: delete large datasets
     - :ref:`cleanup-experiment`
   * - Set the axes, titles and legend of a graph or an image; draw on it
     - :doc:`how_to_axes_legend`
   * - Make a figure with panels (a), (b), (c) for a paper
     - :doc:`figure_page`
   * - Do the same steps on many files
     - :doc:`macros`
   * - Work faster with the keyboard
     - :doc:`basics/shortcuts`
   * - Use athina without installing Python; keep it up to date
     - :doc:`standalone_app`
   * - See what changed in a release
     - :doc:`whats_new`
   * - Align, filter, normalise, export…
     - :doc:`user_guide`

.. toctree::
   :maxdepth: 1
   :caption: Start here
   :hidden:

   getting_started
   first_steps
   standalone_app

.. toctree::
   :maxdepth: 1
   :caption: Basics
   :hidden:

   basics/importing
   basics/hdf5_profiles
   basics/data_browser
   basics/metadata
   basics/image_window
   basics/z_profile
   basics/line_profile
   basics/plane_profile
   basics/slice_viewer
   basics/xmcd
   basics/four_d
   basics/spaces
   basics/saving
   basics/shortcuts

.. toctree::
   :maxdepth: 1
   :caption: Going further
   :hidden:

   user_guide
   how_to_axes_legend
   figure_page
   scan_list
   macros
   profilers
   data_essentials

.. toctree::
   :maxdepth: 1
   :caption: Reference
   :hidden:

   program_reference
   whats_new

.. toctree::
   :maxdepth: 1
   :caption: API reference
   :hidden:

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

Licence: GPL-3.0-or-later.
