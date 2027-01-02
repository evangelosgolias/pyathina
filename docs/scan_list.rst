.. _scan-list:

Scan list
=========

The scans in your data folder while you measure: which one is running, how many
images it has, what they look like, and a note of yours on each. A star marks the good
ones, a curve grows while a scan runs, and one click makes a stack of a scan. At the end of
the week the list is a summary of your beamtime.

**File > Scan List…** opens it. Choose the folder with your data once; athina
remembers it.

.. figure:: _static/manual/scan-list.png
   :alt: The scan list with a running scan, its notes and the images of the scan that is chosen
   :width: 100%

   Made-up scans of an evening

1. **Folder**: type it, or **Choose…**. All folders in it are looked through, however
   deep.
2. **Refresh** looks at once. **Look every 30 s** does it by itself while the window is
   open. The time is in **Preferences > Scan List** (5 s to an hour).
3. **Show**: all scans, only those with a note, or only those with a star. **Filter** shows
   the rows with all the words you type, in any column. The line below the list says how many
   rows are hidden. Each time athina starts, the list shows all scans again.
4. **The list**, the newest scan first. Click a title to sort by it, and the star before a
   scan to mark it.
5. **The images** of the scan you click, with a slider, and what the header of the image
   says: field of view, exposure, start voltage. Draw a rectangle on the image for the curve
   below it.
6. **Run Macro ▾**, **Export ▾** and **Import as Stack**.

What is a scan
--------------

The files of one folder that have the same session and ScanID in their names. athina knows
the names of the beamline MAXPEEM:

.. code-block:: text

   20260612_101530-20260610-0390.dat           time of the image, session, ScanID
   20260428_092010-20260428-0019-000032.dat    time of the series, session, ScanID, number

Are your files called in another way? Tell athina how: see :ref:`scan-names`.

Two scans in one folder are two rows, and the same ScanID in another session is
another scan. What these folders are called does not matter: athina shows it and reads
nothing into it.

A folder with a series of other images, ``scan101.dat``, ``scan102.dat`` and so on, is a scan, too, and
the name of the folder is its ScanID: see :ref:`scan-folders`.

Every other image has a row of its own, by its name: a single image you saved, in any
format athina imports (:doc:`file_formats`). Text files, athina experiments, hidden files
and downloads that go on are left out, also when they have the name of a scan. So are
pictures or TIFF files beside the ``.dat`` files of a scan with the same names. ``.tif`` and ``.tiff`` are
one kind of file. Files that are empty are not counted, nor is an image that is there only as another kind of
file than the rest, nor those that are no image inside, a damaged one for example; and
a missing running number is noticed. Point at the number of files to see which.

.. _scan-names:

File names of a scan
--------------------

**Preferences > Scan List** has a table with a line for each kind of file name. **Add** makes a new
line. Its pattern is the name of a file without its ending, with words in braces in place of
what changes:

.. list-table::
   :widths: 24 76

   * - ``{scan}``
     - The ScanID, digits only. 0390 and 390 are the same scan.
   * - ``{name}``
     - A ScanID of any text, as long as possible. 0012 and 12 are two scans.
   * - ``{number}``
     - Digits that count the images of a scan.
   * - ``{date}`` ``{time}``
     - When the image was taken: 20260612 and 101530. Use both.
   * - ``{session}``
     - The date of the session: 20260610.
   * - ``*``
     - Any text, or none.
   * - ``?``
     - Exactly one character.

Some examples. **Guide** shows them, too, and a click there adds the line:

.. code-block:: text

   20260612_101530-20260610-0390.dat    {date}_{time}-{session}-{scan}
   Co_scan12_0001.tif                   {name}_{number}
   Fe_L3_0012_avg.tif                   {name}_{number}_*
   run7 image 003.tif                   run{scan} image {number}

* ``{scan}`` or ``{name}`` is needed, and only one of them. Each word can be there once.
* All the rest must be the same in the name, large and small letters too.
* The lines are tried from the top. The first ticked one that fits a file counts.
* **Careful with** ``*``: what it covers is not looked at. With ``*_scan{scan}`` the files
  Co_scan12 and Fe_scan12 in one folder become one scan.
* Without ``{date}`` and ``{time}`` the images are in the order of ``{number}``; without that, in
  the order of the times of the files.

**Try it**: type the name of a file, or choose one, and athina says which line fits and what it reads.
The file itself is not opened.

A scan list that is open changes with **Apply** or **OK**. **Restore Defaults** brings the lines of
MAXPEEM back.

.. _scan-folders:

A folder that is a scan
-----------------------

Some instruments make a folder for each scan and only count the images in it. With the tick **A folder
with a series of images is a scan** in the same tab, which is on at first, such a folder is one row,
and its name is the ScanID:

.. code-block:: text

   Co film 5 nm/scan101.dat, scan102.dat, scan103.dat …
   Fe edge/Fe SV=58.6.dat, Fe SV=58.8.dat, Fe SV=59.dat …

* The names fit no line of the table, and are the same except for **one number**. The images are in the
  order of that number: 2 comes before 10, 58.6 is one number, and SV -2 comes before SV 1. Where run 1.9 and
  run 1.10 are there, 10 comes after 9. Energies such as 700.10 eV, 700.25 eV and 700.9 eV are decimal
  numbers, when the unit or "E=" is there, too. But when all have
  a minus and no "=" before it, Co -1, Co -2 and so on, it is taken for a dash: 1 comes before 2.
* **The folder has no other folders in it.** The folder you chose counts, too.
* **The series is more than half of the images there** that fit no line. The others keep a row of their
  own, so an overview you save beside a scan of two or more images changes nothing.
* The first image alone in its folder is already the scan, so your note on it stays when the second comes.
* Names in which more than one number changes, a date and a time for example, are no series: each image
  has a row of its own. Add a line for them.

When the folder is no such scan any more, because you made a folder in it, for example, each image has a
row of its own again. Your note and star on the scan are kept in ``ScanNotes.csv``, and the line below the
list tells you of the note. They are back as soon as it is a scan again.

Running or finished
-------------------

.. list-table::
   :widths: 24 76

   * - **running**
     - New images still come.
   * - **finished**
     - A newer scan of the session has begun, or no image has come for five times as long
       as usual between two images of this scan. (Without a session in the names, or with
       ``{name}``, only the second.)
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

.. _scan-stars:

**The star** in the first column marks a scan or an image: click it, or press **⌘E**
(**Ctrl+E** on Windows and Linux) for all selected rows. The row turns yellow. Do it again to
take the star away.

The notes are saved as you type: on your computer at every pause, and with **Return** in the
file ``ScanNotes.csv`` in the folder you chose:

* **It is a table for Excel**: session, ScanID, path, start, number of files, note, mark, and the
  offset of the start from UTC, *+02:00* say, so that the notes find their images also on a
  computer in another time zone. (Notes typed with athina 1.80.4 or older have none.) Add lines
  and columns of your own, *Notes 2* for example; athina keeps them.
* **The stars are in the column "Marked"**: *yes*, or *no* where a star was taken away. You can
  write there, too: *x* or anything else is a star, *no* or *0* is none. A file from an older
  athina gets this column with the first star. Older versions of athina leave it as it is.
* **Others can write in it, too**, on another computer or in Excel. athina reads it at
  every look and again before it writes. When two people have changed the same note, both
  texts stay, with a semicolon between them. That is so also when they write in the same
  moment: athina looks at the file once more two seconds later. (A cloud folder can take longer than
  that to bring the other file. Then only the last text stays.) Of a star the last change counts.
* **When Excel saves an old copy** over newer notes of yours, athina puts them back, once.
  When they go a second time somebody means it: athina tells you, and they stay only on your
  computer.
* **From Excel, save as "CSV UTF-8"**. A plain CSV file is in the letters of one language,
  and athina takes them for those of your computer's. Lines that nobody changes stay as they
  are in any case. Signs that these letters do not have, ∥ or → for example, become question
  marks. athina puts them back, once, in the notes that were typed on your computer. A line that
  you change in athina to one with such a sign is written in UTF-8 between the others: athina
  reads both, but Excel then shows wrong letters in some lines, and the line below the list says
  so once. So keep the file in UTF-8 from the start.
* **Where you may not write**, or when the drive is gone, the notes stay on your computer,
  and the line below the list says so. They go into the folder as soon as that is possible.

  All that you typed is on your computer in any case, in a table of the same name beside
  athina's settings:

  - macOS: ``~/Library/Application Support/pyathina/ScanNotes.csv``
  - Windows: ``%LOCALAPPDATA%\pyathina\ScanNotes.csv``
  - Linux: ``~/.local/share/pyathina/ScanNotes.csv``

  The stars are in ``ScanMarks.csv`` beside it.

* The notes belong to the folder you chose. When there are others in a folder in it, or
  around it, the line below the list tells you which one to choose.
* A scan or an image keeps its note when you rename its folder, and an image also when you
  rename it, also when you save a new one under the old name. athina knows a scan by its
  session and ScanID, and an image by its time. A scan without a session it knows by its time, too.
  Where it does not,
  the line below the list says that there are notes on files that are not here now.
* **When you change the file names of a scan** in the Preferences, no note is lost. A note on an
  image that is part of a scan now has no row; the line below the list says so. It is back
  when you change the Preferences back. The same is true when an image becomes part of a
  :ref:`folder that is a scan <scan-folders>`.
* A ScanID that is any text (``{name}``, or a folder) has a tab before it in the table. So
  Excel does not make 12 of 0012, or a date of 3-4. Leave the tab there.

This is the only file athina writes there by itself. Your data files are never changed, renamed or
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

When the files of a scan hold several images each, the preview and the curve take the first one
of every file and say so. An import has them all.

An image that a cloud drive keeps *online only* is not downloaded for this; the preview
says so (:ref:`cloud-files`).

.. _scan-curve:

The curve of a region
---------------------

Is the edge there, and can you stop? Draw a rectangle on the image with the mouse. The curve
below it is the mean in the rectangle for each image of the scan. While the scan runs, new points
come with the new images.

* It is the mean of the measured pixels, not of the small picture on the screen. Point at the
  text below the curve to see which pixels.
* **A gap** is an image that is not read yet, or cannot be read. The text says how many are there:
  *Mean in the rectangle, 40 of 88 images*. Of a scan with more than about 750 images only a part
  is read, and those near the slider.
* **Click on the curve** to see that image.
* **The rectangle stays** when you click another scan, as long as its images have the same size.
  **✕** removes it.

The curve is there to look at. To work with a spectrum, import the scan.

Import a scan
-------------

**Import as Stack**, or a double-click on the row, makes one dataset in the current data
folder: ``w0390`` for the scan 0390, ``Co_scan12`` for the scan Co_scan12. Its images are in the order of time, and your note goes
into the dataset's note.

* **Several rows** become a dataset each. A single image has **Import Image**.
* **A scan that is running** can be imported, too: with the images that are there by now.
  The newest file is left out when it is not whole yet, and athina names it. Import the
  scan again when it is finished.
* **What is missing is told**: empty files, files that are no image inside (damaged ones,
  or a table with the name of the scan), an image that is there only as another kind of file, a
  running number that no file has, a file that went
  since the list was read. Every image after it has moved up by one. (Where the names are the same
  except for one number, a long gap is not told: the number can be an energy.)
* **When all files of the list are gone** and others have the name of the scan, nothing is imported: your
  note is on the old ones. Wait for the next look.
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
free for you to fill in, and so do the dark image and the flat field in a macro of **From History**:
select only the scans that you measured, and choose those in its window.

.. _scan-export:

A summary of the beamtime
-------------------------

**Export ▾** writes the rows that are shown, in their order. When you have selected more than one
row, it writes only these, and the menu says so. **Show** and **Filter** choose for you: only the
scans with a star, for example.

* **PDF…** is a summary to print or to send: pages of A4 with the name of the folder, the days and
  the number of scans. Each scan has its middle image, ScanID, start, path, number of files, size,
  state, star, and the whole note. In place of an image that cannot be read, or is online only,
  there is a frame that says why. **Cancel** stops it, and nothing is written.
* **Table (CSV)…** has all columns, with whole dates and the sizes in bytes, for Excel. 0390 has a
  tab before it there, so that Excel does not make 390 of it.

When the drive is slow, or goes
-------------------------------

athina looks in the background. A slow drive slows nothing else down, and the next look
comes only after the last one has ended. When the drive does not answer, or the folder is
gone, the line below the list says so. The list stays as it was, and athina goes on
looking.

The address of a server (``smb://server/data``) is no folder yet: connect to it first, in the
Finder with **Go > Connect to Server**, then choose the folder below ``/Volumes``.

See also: :doc:`basics/importing` · :doc:`macros`
