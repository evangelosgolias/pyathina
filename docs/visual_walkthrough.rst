Visual walkthrough
===================

Follow one stack from import to a saved spatial profile. These are real
pyAthina interfaces using **synthetic demonstration data**, not experimental
measurements. Numbered arrows identify controls; colours and window decoration
can vary with your platform. Click any illustration to view it at full size.

1. Import source files
----------------------

Click **Import** in the Data Browser and choose a folder. Select files, then choose **Load** for
separate datasets or **Load as stack** for one sequence. Here the example files are
NumPy images; TIFF and DAT follow the same workflow.

.. figure:: _static/guide/loader.svg
   :alt: Import window with arrows identifying folder selection, source files, Load versus Stack, and experiment browsing.
   :width: 100%
   :target: _static/guide/loader.svg

   Import files from disk into the current experiment.

2. Inspect the imported stack
-----------------------------

Select the stack in Data Browser. Toggle **Details** and check Inspector for
axis calibration; the example stack has spatial coordinates in micrometres
and photon energy in eV. Fast double-click the dataset to open it.

.. figure:: _static/guide/browser.svg
   :alt: Data Browser with a selected synthetic energy stack and arrows to the destination folder, dataset tree, details tabs, and Details button.
   :width: 100%
   :target: _static/guide/browser.svg

   The experiment tree contains loaded data; the Import window shows files on disk.

3. Explore and draw a sampling line
-----------------------------------

Use the layer slider to choose an image. **Auto** adjusts contrast; **Hist**
reveals intensity limits. In **Window > Operations Panel**, choose Profiler
and **Line**, then draw across a feature. The yellow line below is the sampling
path, with handles at its endpoints. Drag the handles or line to reposition it.

.. figure:: _static/guide/image-profile.svg
   :alt: Calibrated synthetic domain image with a yellow sampling line, histogram, layer slider, and arrows identifying contrast, histogram, sampling line, and Copy.
   :width: 100%
   :target: _static/guide/image-profile.svg

   A line across the image defines where the spatial profile samples intensity.

4. Choose the profile type
--------------------------

See :doc:`profilers` for what each profiler measures and how width and
calibration affect the result.

Check the target at the top of Profiler, then press **Plot line profile**.
For a spectrum through the stack, draw an area instead and press **Plot
z-profile**. **Plot plane profile** makes a distance-versus-layer image.

.. figure:: _static/guide/profiler.svg
   :alt: Profiler panel with arrows to the active source, Line drawing tool, Plot z-profile, and Plot line profile.
   :width: 100%
   :target: _static/guide/profiler.svg

   Geometry and profile type determine what is sampled. See :doc:`how_to_profiles`.

5. Align layers when needed
---------------------------

If features move through the stack, align it before comparing layers or
extracting a Z profile. The Drift tab offers automatic and manual
alignment. Choose a reference and method, run the correction, then inspect
several layers. Start with Correlation for general alignment or Phase for
translation-only shifts.

.. figure:: _static/guide/drift.svg
   :alt: Drift panel showing registration methods, reference layer and ROI settings, with arrows to automatic drift, auto ROI drift, manual drift, and backup recovery.
   :width: 100%
   :target: _static/guide/drift.svg

   This is a control overview; the demonstration stack does not require drift
   correction. See :doc:`user_guide` for the alignment workflow.

6. Inspect and keep the curve
-----------------------------

The line profile below comes from the yellow line in step 3. Adjust
**Profile width** to change the averaging strip, use **Measure** to inspect
coordinate differences, and press **Save** to retain the curve with its source
geometry. Finish with **File > Save Experiment**.

.. figure:: _static/guide/profile-result.svg
   :alt: Extracted spatial profile from the synthetic image, with arrows identifying sampling width, intensity curve, measurement controls, and Save.
   :width: 100%
   :target: _static/guide/profile-result.svg

   Saving a curve and saving the experiment are separate steps.

Continue with :doc:`user_guide` for processing and export recipes, or
:doc:`program_reference` for individual controls and calculation details.
