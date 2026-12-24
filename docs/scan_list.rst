.. _scan-list:

Scan list
=========

The scans in your data folder while you measure: which one is running, how many
images it has, what they look like, and a note of yours on each. One click makes a
stack of a scan.

**File > Scan List…** opens it. Choose the folder with your data once; athina
remembers it.

.. figure:: _static/manual/scan-list.png
   :alt: The scan list with a running scan, its notes and the images of the scan that is chosen
   :width: 100%

   Made-up scans of an evening

1. **Folder**: type it, or **Choose…**. All folders in it are looked through, however
   deep.
2. **Refresh** looks at once. **Look every 30 s** does it by itself while the window is
   open. The time is in **Preferences > Workspace > Folder Monitoring** (5 s to an hour).
3. **Filter** shows the rows with all the words you type, in any column.
4. **The list**, the newest scan first. Click a title to sort by it.
5. **The images** of the scan you click, with a slider, and what the header of the image
   says: field of view, exposure, start voltage.
6. **Run Macro ▾** and **Import as Stack**.

What is a scan
--------------

The files of one folder that have the same session and ScanID in their names:

.. code-block:: text

   20260612_101530-20260610-0390.dat           time of the image, session, ScanID
   20260428_092010-20260428-0019-000032.dat    time of the series, session, ScanID, number

Two scans in one folder are two rows, and the same ScanID in another session is
another scan. What your folders are called does not matter: athina shows it and reads
nothing into it.

Every other image has a row of its own, by its name: a single image you saved, in any
format athina imports (:doc:`file_formats`). Text files, athina experiments, hidden files
and downloads that go on are left out, also when they have the name of a scan. So are
pictures or TIFF files beside the ``.dat`` files of a scan with the same names. Files that
are empty are not counted, nor those that are no image inside, a damaged one for example; and
a missing running number is noticed. Point at the number of files to see which.

Running or finished
-------------------

.. list-table::
   :widths: 24 76

   * - **running**
     - New images still come.
   * - **finished**
     - A newer scan of the session has begun, or no image has come for five times as long
       as usual between two images of this scan.
   * - **running?**
     - athina has not watched it for long enough. This takes one or two looks, and more
       where the images come slowly.
   * - **…, imported**
     - All its files are in your experiment.
   * - **…, partly imported**
     - Only some are: you imported it while it was running, perhaps. Point at it to see how
       many, and import it again.

The clocks of the file server and of your computer do not matter: athina measures by its
own clock how long it has been quiet.

Notes
-----

Select a row and type: that is its note. **Return** and a double-click on the note open
it, too. What you type goes after what is there. **Return** ends it, **Esc** takes it
back, **Tab** goes on to the next row.

The notes are saved as you type: on your computer at every pause, and with **Return** in the
file ``ScanNotes.csv`` in the folder you chose:

* **It is a table for Excel**: session, ScanID, path, start, number of files, note. Add
  lines and columns of your own; athina keeps them.
* **Others can write in it, too**, on another computer or in Excel. athina reads it at
  every look and again before it writes. When two people have changed the same note, both
  texts stay, with a semicolon between them.
* **When Excel saves an old copy** over newer notes of yours, athina puts them back, once.
  When they go a second time somebody means it: athina tells you, and they stay only on your
  computer.
* **From Excel, save as "CSV UTF-8"**. A plain CSV file is in the letters of one language,
  and athina takes them for those of your computer's. Lines that nobody changes stay as they
  are in any case. Signs that these letters do not have, ∥ or → for example, become question
  marks. athina puts them back, once, in the notes that were typed on your computer.
* **Where you may not write**, or when the drive is gone, the notes stay on your computer,
  and the line below the list says so. They go into the folder as soon as that is possible.

  All that you typed is on your computer in any case, in a table of the same name beside
  athina's settings:

  - macOS: ``~/Library/Application Support/pyathina/ScanNotes.csv``
  - Windows: ``%LOCALAPPDATA%\pyathina\ScanNotes.csv``
  - Linux: ``~/.local/share/pyathina/ScanNotes.csv``

* The notes belong to the folder you chose. When there are others in a folder in it, or
  around it, the line below the list tells you which one to choose.
* A scan or an image keeps its note when you rename its folder, and an image also when you
  rename it, also when you save a new one under the old name. athina knows a scan by its
  session and ScanID, and an image by its time. Where it does not,
  the line below the list says that there are notes on files that are not here now.

This is the only file athina writes there. Your data files are never changed, renamed or
deleted.

The images
----------

Click a scan and move the slider. The images are read while you look: every eighth first,
then those near the slider. Until the one you want is there, the nearest one is shown with
its own number: *Image 72 of 126 (reading 75 …)*. Each image has its own contrast.

Of a scan that is running you see the newest image, and new ones follow as long as the
slider is at its end. While the newest one is still being written, the one before it is
shown, and athina tries again every second for a while. When the drive does not answer, the
preview says so.

An image that a cloud drive keeps *online only* is not downloaded for this; the preview
says so (:ref:`cloud-files`).

Import a scan
-------------

**Import as Stack**, or a double-click on the row, makes one dataset in the current data
folder: ``w0390`` for the scan 0390. Its images are in the order of time, and your note goes
into the dataset's note.

* **Several rows** become a dataset each. A single image has **Import Image**.
* **A scan that is running** can be imported, too: with the images that are there by now.
  The newest file is left out when it is not whole yet, and athina names it. Import the
  scan again when it is finished.
* **What is missing is told**: empty files, files that are no image inside (damaged ones,
  or a table with the name of the scan), a running number that no file has, a file that went
  meanwhile. Every image after it has moved up by one.
* **Cancel** ends it at any time, also when the drive does not answer. Only HDF5 files can
  keep it waiting: while one is being read from a drive that stops in that moment, athina
  stands still until the drive answers.

Give a scan to a macro
----------------------

**Run Macro ▾** lists your macros that take files (:ref:`macros`). A macro with an argument
``files`` gets all files of the scan as one list; one with ``file`` alone has a run for each
of them. They are the files that are there now, as for an import:

.. code-block:: python

   def averaged_scan(files, method="Phase"):
       """The average of a scan, its drift corrected."""
       return Average(Drift(Load(files), method))

Select two scans for a macro with two such arguments, ``plus_files`` and ``minus_files``:
the older scan goes into the first one. An argument ``flat_file`` beside ``files`` stays
free for you to fill in.

When the drive is slow, or goes
-------------------------------

athina looks in the background. A slow drive slows nothing else down, and the next look
comes only after the last one has ended. When the drive does not answer, or the folder is
gone, the line below the list says so. The list stays as it was, and athina goes on
looking.

The address of a server (``smb://server/data``) is no folder yet: connect to it first, in the
Finder with **Go > Connect to Server**, then choose the folder below ``/Volumes``.

See also: :doc:`basics/importing` · :doc:`macros`
