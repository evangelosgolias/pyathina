Metadata and notes
==================

athina keeps everything about a dataset with it: axes and units, source
file, acquisition values, processing history and your notes.

.. figure:: ../_static/manual/metadata.png
   :alt: The metadata window with a dataset note.
   :width: 560px

   **Actions > Show metadata** (⌘I) in the Data Browser.

1. **Everything recorded** — axes, units, source file, acquisition values and
   processing history, as a table of fields and values; nested entries fold
   out. Type in **Search metadata…** to find an entry. Times stored in UTC
   show in your local time. ⌘C or a right-click copies a value exactly as
   stored, or **Copy all metadata**.
2. **Dataset note** — your observations; they travel with the dataset.
3. **Save note** — stores the note. Save the experiment to keep it.
   Saving the experiment also stores a note you typed and did not save yet,
   as it does the text of an open notebook.

Where to look
-------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Place
     - Shows
   * - **Inspector** tab
     - A quick look at the selected item: the same searchable table. Open
       **Details** (Space) in the :doc:`data_browser`.
   * - **History** tab
     - Every operation that produced the dataset, with its parameters
       (:doc:`../provenance`).
   * - **Show metadata** (⌘I)
     - Everything, plus the editable **Dataset note**.
   * - **Notebooks**
     - Experiment-wide notes with pictures (:ref:`notebooks`), in **UserData**, below.

.. _user-data:

UserData
--------

What you write yourself is in one place, the folder **UserData** at the top of the Data
Browser: your notebooks, the pages of :ref:`Graph > New Figure <figure-page>`, and the notes
you typed in the :ref:`scan list <scan-list>`. It appears with the first of them, and it is
saved with the experiment. The scan notes there are a copy, one row for each data folder:
``ScanNotes.csv`` beside your data is the original, and the copy follows it.
Double-click a row to open it, right-click it to rename or remove it. (The scan notes
have the name of their data folder.)

.. figure:: ../_static/manual/user-data.png
   :alt: UserData at the top of the Data Browser, with a figure and a notebook
   :width: 60%

   UserData (1) with a figure and a notebook

It cannot be lost by accident. athina asks before it removes a row. To remove the whole
folder, select it, choose **Actions > Remove** and type its name: the window says what
would be lost. The console and your macros cannot remove it, and it is no place for datasets.

.. _notebooks:

Notebooks
---------

A notebook is your lab book in the experiment: text, tables and pictures. **Window > Scripts >
Notebooks > New notebook...** makes one; a double-click in **UserData** opens it again.

.. figure:: ../_static/manual/notebook.png
   :alt: A notebook under Read, with a list, a table and a graph
   :width: 75%

   **Write** (1), **Read** (2), **Add Picture…** (3) and **Export** (4)

**Write** is where you type, and where you see your pictures. The text is Markdown, which is
easy to read as it is:

.. code-block:: text

   # Heading
   ## Smaller heading
   - a point of a list
   1. a numbered list
   **bold**, *italic*, `code`
   [the beamline](https://www.maxiv.lu.se)

   | Sample | T (K) |
   |--------|------:|
   | Co     | 300   |

**Guide** in the window shows all of this side by side: what you type, and what you get. A
click on a name puts the example at the cursor.

**Read** shows the finished page. A line ends where you ended it. Formulas in LaTeX stay as they are typed. A link opens in
your browser when you click it.

**Plain text.** Some signs of plain notes are signs of Markdown, too: ``5*3*2`` shows an italic 3
without its stars, and a line that begins with ``+ 3 V`` becomes a point of a list. Untick
**Markdown** beside the title, and the notebook is plain text: **Read** and both exports show it
exactly as you typed it, with its pictures. athina keeps the tick for each notebook. Notebooks
of athina 1.64 and older are plain text until you tick it. In a Markdown notebook, put a
``\`` before such a sign, or write `` `5*3*2` `` as code. Your text itself is never changed.

**Pictures.** Copy a graph or an image in athina (⌘C, Ctrl+C on Windows and Linux) or take a
screenshot, then paste it under **Write**. You can also drop PNG, JPEG and TIFF files there, or
choose them with **Add Picture…**. You see the picture in the text, with its caption below it,
with **Markdown** ticked or not.

* A picture is like a letter: put the cursor before or after it, press Backspace to remove it,
  or copy and paste it. A click selects it.
* Double-click a picture, or right-click it and choose **Caption and Width…**, to change its
  caption and how wide it is, in % of the page. With an empty width it has its own size.
* In the text of the notebook a picture is a line such as

  .. code-block:: text

     ![Picture 1](picture-1.png "50%")

  with the caption in the square brackets, and the width. You can type such a line yourself for
  a picture of this notebook: it becomes the picture when the cursor leaves the line. Another
  program gets this line when you copy text with a picture.
* To see and change these lines, right-click the text and tick **Show Pictures as Text**. athina
  keeps the tick, for all notebooks.
* When you remove a picture, it leaves the file at the next Save. While the experiment is open,
  Undo still brings it back.
* A picture wider or higher than 4000 pixels is made smaller, and athina says so. An image of
  16 bits (TIFF of a camera) is shown from its darkest to its brightest pixel. It is a
  picture for the eye: import the file to work with its values.
* athina loads no picture from the web or from a file that the text names. It says so in its
  place.
* When you copy text with pictures to another notebook, its pictures come along. When you paste
  from Word or Excel, you get the text.

**Export** writes the notebook as a file:

* **PDF…**: pages of A4 with page numbers, and text that you can select and search.
* **Markdown…**: a ``.md`` file for other programs, and beside it a folder with the pictures,
  for example ``Log.md`` and ``Log pictures``. Keep the two together.

The pictures are saved in the experiment file. Large ones make it larger: the Data Browser
shows their size in the row of the notebook. athina 1.63 and older show the text of the
notebook, with the lines of the pictures. They keep the pictures when they save the
experiment, but copying a whole experiment into another one (**Browse…**) leaves them behind
there.

.. _folder-notes:

Folder notes
------------

A folder can have a note too: the sample, the conditions, what you
concluded from its data.

1. Right-click the folder in the Data Browser > **Folder note…**, or select
   it and choose **Show metadata** (⌘I). Every folder has one, root too.
2. Write, then press **Save note**. Save the experiment to keep it.

The note shows when you hover over the folder, in **Details** and in the
**Inspector** tab. It stays with the folder when you rename or move it,
and comes along when you drag the folder in from another experiment
(**Browse…**). In the console, ``Note root:'Sample A':, "annealed"``
adds a line to a folder's note; a path ending in ``:`` is a folder
(:doc:`../console_guide`).

Good to know
------------

* **Missing calibration?** Axes then show pixels and layer numbers. Fix it
  with **Data > Change Scaling…** (:ref:`more <change-scaling>`).
* **ROI stats** in the image marquee menu reports region statistics
  (:doc:`image_window`).
* Metadata, notes (dataset and folder) and history are saved inside the
  experiment ``.h5``.

See also: :doc:`data_browser` · :doc:`../data_model` · :doc:`../provenance`
