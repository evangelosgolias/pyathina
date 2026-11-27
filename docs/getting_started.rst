Start here: your first experiment
=================================

This walkthrough takes you from an image file to a saved experiment and a
reusable profile. A TIFF image or an Elmitec DAT file is enough; use a stack
if you also want to extract a spectrum through its layers.

For a tour with annotated interface screenshots, see :doc:`visual_walkthrough`.

Install and launch
------------------

Install pyAthina in a Python environment, then launch it:

.. code-block:: console

   pip install pyAthina
   python -m pyAthina

For installation from source and documentation builds, see
:doc:`program_reference`.

1. Create an experiment and load data
-------------------------------------

Choose **File > New Experiment**. Click **Import** at the bottom of the Data
Browser (or **Window > Import...**), then use **Set root...** to browse to your
data folder. Select a file and press **Load**.
To combine compatible files into one stack, select them together and press
**Load as stack** instead. Selected folders contribute their DAT files.

Use **File > Open Experiment...** to resume a native pyAthina experiment.
Opening a project and importing image files are different actions: importing
adds datasets to your current experiment.

2. Display and check calibration
--------------------------------

Switch to **Data Browser**, select the imported dataset, and press **Display**
(or fast double-click it). **Inspector** shows dimensions, coordinates, units,
and metadata. If calibration is missing, coordinates are pixel/layer indices;
use **Set dataset scaling** in the browser actions to enter known calibration.

For a stack, use the layer controls or scroll over the image to change layers.
Hold Shift while scrolling to zoom. Drag the image to pan when no drawing tool
is active. Press **Auto** to set contrast, or **Hist** to adjust its limits.
Contrast changes how the image looks, without changing its numerical values.

3. Extract a profile
--------------------

Open **Window > Operations Panel** and go to the Profiler controls. Activate
your image window, press **Plot line profile**, then draw a line on the image.
Drag its endpoints to adjust it and set **Profile width** in the profile
window. Press **Save** there to keep the curve and its sampling geometry.

For a stack spectrum, press **Plot z-profile**, draw an area, and choose mean
or summed intensity. Each layer contributes one point at its Z coordinate.
The saved profile appears in the Data Browser.

4. Process, inspect, and save
-----------------------------

Select your source again before choosing another operation. For example,
**Average stack** produces an image from a stack. Read the operation dialog
and check the result and its **History** before continuing; some operations
edit the selected dataset while others create a result.

Choose **File > Save Experiment As...** and save a native ``.h5`` experiment.
This keeps datasets, calibration, saved profiles, metadata, notes, and workspace
information together. Use **Save Experiment** as you work. Saving a figure or
exporting a TIFF is a separate step and does not save the whole experiment.

Next steps
----------

* :doc:`user_guide`: short recipes for processing, drift correction,
  measurements, magnetism, export, and workspace tools.
* :doc:`data_essentials`: what images, stacks, profiles, coordinates, and
  history mean in pyAthina.
* :doc:`program_reference`: complete control descriptions and technical details.
