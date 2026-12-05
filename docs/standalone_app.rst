.. _standalone-app:

The standalone app and updates
==============================

The standalone app is athina with its own Python and everything athina
needs, in one application: there is no Python to install first. It keeps
itself up to date from PyPI. athina installed with pip says when a newer
release is out.

Install the app
---------------

macOS 13 or later, on a Mac with Apple silicon:

1. Open the disk image (``athina-1.10.0.dmg``) and drag **athina** to
   **Applications**.
2. The first time, macOS may say that it cannot check athina for malicious
   software: the app is not notarized by Apple. Open **System Settings >
   Privacy & Security**, press **Open Anyway** next to the message about
   athina, and confirm. From then on athina opens directly.

The app comes with the versions of athina's requirements (Qt, NumPy, SciPy…)
that athina's tests ran with. It shares its preferences, recent files and
autosave copies with athina installed with pip.

Updates
-------

.. figure:: _static/manual/update-window.png
   :alt: The window that offers a newer athina.
   :width: 440px

   A newer athina is out.

1. **What's new** — the changes, on the :doc:`whats_new` page.
2. **Later** — the check at start does not offer this version again for a
   day.
3. **Update** — downloads and installs it in the background.
4. **Check for updates when athina starts** — also in **Preferences >
   Workspace**.

* **At start**, a few seconds after athina opens, it asks PyPI for the
  newest release. Only the version number is asked for: nothing about you
  or your data is sent. Nothing is shown when athina is up to date.
* **Help > Check for Updates…** (on macOS **athina > Check for Updates…**)
  asks at any time, and also says when athina is up to date.
* **Update**: the window and **Window > Background Tasks** show how far it
  is. athina can be used meanwhile, and **Stop** leaves everything as it
  was. Only the new athina, and whichever of its requirements it needs
  newer, are downloaded.
* **Restart now** closes athina, asking to save the open experiment first,
  and starts the new release. **Later** keeps the running one until athina
  starts again.

An update never changes the app itself. It goes to athina's own folder:

- macOS: ``~/Library/Application Support/pyathina/updates``
- Windows: ``%LOCALAPPDATA%\pyathina\updates``
- Linux: ``~/.local/share/pyathina/updates``

Older updates are removed once no athina runs from them. To go back to the
release the app came with, quit athina and delete that folder.

If an update does not start, athina starts as the app came with it and
says why; **Help > Check for Updates…** installs it again. A new app (a
newer disk image) starts its own athina and forgets the updates made for
the old one.

Updates use pip's own settings: a proxy or a local package index set in
``pip.conf`` or with ``PIP_PROXY`` or ``PIP_INDEX_URL`` works for them too.
On computers without internet, turn the check at start off; the
environment variable ``PYATHINA_NO_UPDATE_CHECK=1`` turns it off as well.

athina installed with pip
-------------------------

The check works the same way, but instead of **Update** the window shows
the command that updates athina, for example
``pip install --upgrade pyathina`` in athina's environment.

Build the app
-------------

From a source checkout, with Python 3.13:

.. code-block:: console

   .venv/bin/python standalone/pin_requirements.py
   python3.13 standalone/build_app.py

``pin_requirements.py`` writes ``standalone/constraints.txt``, the versions
of athina's requirements installed where athina's tests run, which the app
then comes with. ``build_app.py`` builds the app with `Briefcase
<https://briefcase.readthedocs.io>`_ in ``~/Library/Caches/pyathina-standalone``
(``--work-dir`` builds elsewhere; not in a synced folder such as OneDrive,
whose file attributes code signing refuses) and prints where the app and
its disk image are. Without ``--identity`` the app is signed ad hoc, which
is why macOS asks before its first start on another Mac; a Developer ID
(``--identity``, ``--notarize``) avoids that.
