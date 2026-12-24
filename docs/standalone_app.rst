.. _standalone-app:

The standalone app and updates
==============================

The standalone app is athina with its own Python and everything athina
needs, in one application: there is no Python to install first. It keeps
itself up to date from PyPI. athina installed with pip says when a newer
release is out.

Install the app
---------------

The app comes with the versions of athina's requirements (Qt, NumPy, SciPy…)
that athina's tests ran with, and with IPython for the console
(:ref:`ipython-console`). It shares its preferences, recent files and
autosave copies with athina installed with pip.

Download it from `athina's newest release on GitHub
<https://github.com/evangelosgolias/pyathina/releases/latest>`_: pick the
file for your computer under **Assets**, as below.

macOS
~~~~~

A Mac with Apple silicon and macOS 13 or later
(``athina-1.14.1-macOS-arm64.dmg``). The app is made for these Macs only:
on a Mac with an Intel processor, install athina with pip.

1. Open the disk image and drag **athina** to **Applications**.
2. The first time, macOS may say that it cannot check athina for malicious
   software: the app is not notarized by Apple. Open **System Settings >
   Privacy & Security**, press **Open Anyway** next to the message about
   athina, and confirm. From then on athina opens directly.

Windows
~~~~~~~

64-bit Windows 10 or 11:

1. Open the installer (``athina-1.14.1.msi``).
2. Windows may say that it protected your PC from an unrecognized app: the
   installer is not signed. Press **More info**, then **Run anyway**.
3. Install athina for yourself alone (no administrator needed) or for
   everyone on the computer. athina is then in the **Start** menu.

To remove it: **Settings > Apps > Installed apps > athina > Uninstall**.

Linux
~~~~~

A package for each distribution, as it runs on the distribution's own
Python:

- Debian 13: ``athina_1.14.1-1.debian-trixie_amd64.deb``
- Ubuntu 24.04: ``athina_1.14.1-1.ubuntu-noble_amd64.deb``
- Ubuntu 26.04: ``athina_1.14.1-1.ubuntu-resolute_amd64.deb``

(A package built here is named with ``~`` for the ``.`` after ``1``; GitHub
changes it.) Install it with apt, which also installs the system libraries
athina needs (Qt's for windows, OpenGL and fonts):

.. code-block:: console

   sudo apt install ./athina_1.14.1-1.ubuntu-noble_amd64.deb

athina is then among the applications, and ``athina`` starts it from a
terminal. ``sudo apt remove athina`` removes it. On other distributions,
install athina with pip.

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
   General**.

* **At start**, a few seconds after athina opens, it asks PyPI for the
  newest release. Only the version number is asked for: nothing about you
  or your data is sent. Nothing is shown when athina is up to date.
* **Help > Check for Updates…** (on macOS **athina > Check for Updates…**)
  asks at any time, and also says when athina is up to date.
* **Update**: the window and **Window > Background Tasks** show how far it
  is. athina can be used meanwhile, and **Stop** leaves everything as it
  was. Only the new athina, and whichever of its requirements it needs
  newer, are downloaded. When it is done the window says so, without taking
  the keyboard from where you type.
* **Restart now** closes athina, asking to save the open experiment first,
  and once it has quit starts the new release. **Later** keeps the running
  one until athina starts again.

.. _stable-experimental:

**Stable or experimental.** **Preferences > General > Updates** chooses which versions
athina offers:

* **Stable versions** (at the start): features that have proved themselves, and corrections.
* **Experimental versions, too**: the newest features first. Their numbers have a *b*,
  ``1.71.0b1`` for example. They can still have faults, so check important results.

When you go back to stable versions, athina does not install an older one: it waits for the
next stable version that is newer than yours. With pip, ``pip install --upgrade pyathina``
always gives the newest stable version, and ``pip install pyathina==1.71.0b1`` an
experimental one.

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

``pin_requirements.py`` writes ``standalone/constraints.txt``, the versions
of athina's requirements installed where athina's tests run, which the app
then comes with:

.. code-block:: console

   .venv/bin/python standalone/pin_requirements.py

``build_app.py`` then builds the app with `Briefcase
<https://briefcase.readthedocs.io>`_ for the system it runs on, in a work
folder outside the repository (not in a synced folder such as OneDrive,
whose file attributes code signing refuses; ``--work-dir`` chooses another),
and prints where the app and what to hand out are; ``--dist`` copies the
latter to a folder of your choice.

- **macOS** (a disk image), on a Mac with Apple silicon, with Python 3.13:
  ``python3.13 standalone/build_app.py``. Without ``--identity`` the app is
  signed ad hoc, which is why macOS asks before its first start on another
  Mac; a Developer ID (``--identity``, ``--notarize``) avoids that.
- **Windows** (an installer), with Python 3.13:
  ``py -3.13 standalone/build_app.py``. ``--identity`` takes a code signing
  certificate's SHA-1 thumbprint; without it the installer is not signed.
- **Linux** (a package for the distribution it runs on), with the system
  Python, which the package uses. On Debian and Ubuntu, install what
  Briefcase needs first:

  .. code-block:: console

     sudo apt install git python3-dev python3-venv build-essential dpkg-dev \
         $(python3 standalone/build_app.py --linux-requires)
     /usr/bin/python3 standalone/build_app.py

For each tagged release (``v1.14.1`` and the like), GitHub builds the disk
image (for Apple silicon), the installer and the packages on its own
computers, at no cost for a public repository, and puts them on the
release's page (``.github/workflows/standalone.yml``). **Actions >
Standalone apps > Run workflow** builds them at any time and keeps them for
a month. GitLab's pipeline builds them only when a pipeline is started by
hand (**Build > Pipelines > Run pipeline**, ``.gitlab-ci.yml``), after the
tests pass: the installer only on GitLab.com, whose runners include
Windows, and the disk image only on a macOS runner named by the CI/CD
variable ``MACOS_RUNNER_TAG``.
