Getting started
===============

From a file on disk to a saved measurement in five steps.

Install and launch
------------------

.. code-block:: console

   pip install pyathina
   pyathina

athina installs as the Python package ``pyathina``, which also names the
command (or ``python -m pyathina``). Building from source: :doc:`program_reference`.
The standalone app needs no Python and keeps itself up to date: `download
it <https://github.com/evangelosgolias/pyathina/releases/latest>`_ for a Mac
with Apple silicon, Windows, Debian or Ubuntu (:doc:`standalone_app`).

Your first session
------------------

No data at hand? **File > Open Example Experiment** makes some, with the steps to
try and the right answers: :doc:`first_steps`.

1. **New experiment.** **File > New Experiment.** The window that opens is the
   :doc:`Data Browser <basics/data_browser>`.
2. **Import.** Press **Import**, **Set root** to your data folder, select
   files and **Load** (or **Load as stack**). → :doc:`basics/importing`
3. **Look.** Double-click the dataset. Press **Hist**, then **Auto**, for
   contrast; drag a marquee and click inside it to zoom.
   → :doc:`basics/image_window`
4. **Measure.** Shift-drag a rectangle and press **Z** for a spectrum, or draw
   a line and press **L** for a line profile. Press **Save** in the profile
   window. → :doc:`basics/z_profile`, :doc:`basics/line_profile`
5. **Save.** **File > Save Experiment As...** — one ``.h5`` file with your
   data, profiles, metadata, notes and windows. Turn on **autosave** for a
   recovery copy in case of a crash. → :doc:`basics/saving`

Three habits
------------

* **Check the target.** Tools act on the front image window or the Data
  Browser selection; panels show their target at the top.
* **Check calibration.** The Inspector shows axes and units
  (:doc:`basics/metadata`). Contrast never changes data values.
* **Save the experiment.** Saving a profile or copying a figure does not save
  the experiment file.

Stuck? Press **⇧⌘H** for every shortcut, or **⌘K** to search commands
(:doc:`basics/shortcuts`).
