Saving and autosave
===================

An experiment is one ``.h5`` file with your data, profiles, metadata, notes,
notebooks, figures (:ref:`figure-page`), Spaces, saved graphs
(:ref:`saved-graphs`) and window layout.
Nothing is kept until you save it. Other programs, such as silx, can open the
file too (:ref:`nexus-in-experiments`).

Saving
------

.. list-table::
   :widths: 38 62

   * - **File > Save Experiment**
     - Save to the current file (the first time it asks for a name).
   * - **File > Save Experiment As…** (⇧⌘S)
     - Save a copy under a new name; you continue in the copy.
   * - **File > Revert Changes…**
     - Go back to the last saved state (after asking).
   * - **File > Open Recent**
     - Reopen a recent experiment. One on a disk or a server that is away
       is listed again when it is back.

Saving writes a temporary file first and then replaces the old one, so a crash
while saving never damages your existing file; who may open the file stays as
it was. athina asks before closing,
or opening another experiment, when there are unsaved changes.

* **Unsaved changes** are shown in the Data Browser's title bar: a dot in the
  close button on macOS, an asterisk after the title elsewhere.
* **Folder gone:** when you renamed or moved the experiment's folder
  meanwhile, or it cannot be reached, **Save** says so and asks where to save.
* **Saved by another athina meanwhile:** when the experiment is open on two
  computers (a cloud drive, a share) and the other one saved it since you
  opened it, **Save** asks before it replaces that version; **Save As…** keeps
  both.
* **Write-protected** experiments (read-only, or *Locked* in the Finder) are
  not replaced: athina says so and offers **Save As…**.
* **session.save()** in the console, a notebook or a macro saves in the same
  way, with an error instead of a question: nothing is saved then.
* **Free space:** the new file needs room beside the old one. When the disk
  has too little, athina says how much is needed and free before it starts,
  and your file stays as it is.
* **Progress:** data is compressed on several cores. A save that takes more
  than half a second shows a progress window; athina waits for it to
  finish before you continue or quit.

Autosave
--------

Autosave keeps a **recovery copy** of the open experiment, so a crash or a
forced restart costs at most a few minutes of work.

.. figure:: ../_static/manual/preferences-saving.png
   :alt: The Saving tab in Preferences.
   :width: 500px

   **Edit > Preferences... > Saving** (on macOS **athina > Settings...**, ⌘,).

1. **Autosave the experiment** — on or off. **Off by default.**
2. **Every** — minutes between copies, **10 by default** (1–240).

How it works:

* Only when something changed since the last copy, and never while drift
  correction, an XMLD fit or spectral analysis is running (it waits for the
  next turn).
* It saves in the background, so you can keep working.
* The copy goes to athina's own folder, **never over your experiment** and
  never into your project folder (no extra syncing on OneDrive or Dropbox):

  - macOS: ``~/Library/Application Support/pyathina/autosave``
  - Windows: ``%LOCALAPPDATA%\pyathina\autosave``
  - Linux: ``~/.local/share/pyathina/autosave``

* **Save Experiment**, opening or creating another experiment, and quitting
  normally delete the copy and stop one still being written (nothing waits
  for it). After saving, the next copy is written only once something
  changes.
* With very large experiments, autosave skips a turn when there is not
  enough free memory or disk space for the copy (it counts each dataset's
  original copy too), and says so in the status bar.
* Unfinished copies left by a crash are removed at a later start.

After a crash
-------------

At the next start athina finds the copy and asks:

* **Recover** — opens it. It belongs to your original file again but is
  **unsaved**: choose **File > Save Experiment** to keep it.
* **Discard** — deletes the copy.
* **Later** — keeps it and asks again at the next start.

When the experiment itself was saved after the copy was made (after **Later**,
or on another computer), athina says so, with both times: the copy is the older
one then.

Autosave is a safety net, not a replacement for saving: save whenever you
reach a result you want to keep.

A damaged file
--------------

When some datasets of an experiment cannot be read (a bad disk, a copy that
went wrong), **File > Open Experiment…** opens the others and lists what is
missing. The datasets of a folder that cannot be read are in one called
*unread folder*. They are open as a new experiment: **Save** asks for a name,
and does not write over the damaged file.

See also: :doc:`data_browser` · :doc:`../getting_started`
