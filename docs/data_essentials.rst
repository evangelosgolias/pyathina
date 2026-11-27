Understand your data
====================

Experiment, folders, and datasets
---------------------------------

An **experiment** is your working project: folders, datasets, notebooks, and
workspace settings. A **dataset** is an image, stack, or one-dimensional
profile. Folders organise datasets; select a folder and choose **Set current
folder** to choose where newly loaded data go. Names are unique inside each
folder. Stable internal identifiers link results to their sources even when
names change.

Images, stacks, and profiles
----------------------------

* An **image** is one two-dimensional intensity map.
* A **stack** contains images sharing an X/Y grid. **Z** identifies each layer:
  it may mean energy, time, angle, or simply layer number. Internally, even a
  single image has a layer dimension: array order is ``(z, y, x)``.
* A **profile** is a one-dimensional curve. A line profile samples distance;
  a Z profile samples the stack coordinate through an area. A plane profile
  is a two-dimensional distance-versus-Z slice, displayed as an image.

Calibration and ROIs
---------------------

X and Y describe image coordinates, with labels and units; Z describes layers.
An uncalibrated import uses indices. Check **Inspector** before interpreting
lengths, areas, energies, or angles. **Set dataset scaling** changes dataset
coordinates; measurement **Set scale...** changes reported measurements only.
A display scale bar uses the calibrated X axis.

A **region of interest (ROI)** selects where to sample or process. Rectangle,
circle, ellipse, and polygon areas are supported for Z profiles; many image
operations specifically require a rectangle. A line ROI defines line and plane
profiles. Saved profiles retain their source and sampling geometry; use
**Show saved profiles** to redisplay it.

History, notes, and persistence
-------------------------------

**Inspector**, **History**, and **Show metadata** let you check source files,
processing parameters, and saved analysis geometry. Dataset notes and experiment
notebooks keep your interpretation alongside the data. Display contrast and
colour maps affect appearance, while processing changes numerical values.

Save the native experiment to preserve this context. Export figures for
presentation, numerical datasets for interchange, and profiles as TXT.
For schema details and format limitations see :doc:`data_model`,
:doc:`provenance`, and :doc:`file_formats`.
