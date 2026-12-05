# athina

athina is an analysis package for spectromicroscopy: photoemission electron
microscopy (PEEM) images, stacks and spectra, and any other image-based data
(LEEM, LEED, XPEEM, PED, µ-XPS, ARPES, STM, XAS, STXM and more). It is the
Python successor to the [athina package for Igor
Pro](https://gitlab.com/evangelosgolias/athina).

**[Download the app](https://github.com/evangelosgolias/pyathina/releases/latest)** ·
**[Manual](https://evangelosgolias.github.io/pyathina/)** ·
**[Getting started](https://evangelosgolias.github.io/pyathina/getting_started.html)** ·
**[What's new](https://evangelosgolias.github.io/pyathina/whats_new.html)** ·
**[PyPI](https://pypi.org/project/pyathina/)**

## Standalone app

The app comes with its own Python, needs nothing else and updates itself.
[Download it](https://github.com/evangelosgolias/pyathina/releases/latest)
and, under **Assets**, pick the file for your computer:

| Computer | File ending in |
| --- | --- |
| Mac with Apple silicon, macOS 13 or later | `-macOS-arm64.dmg` |
| Windows 10 or 11, 64-bit | `.msi` |
| Debian 13 | `debian-trixie_amd64.deb` |
| Ubuntu 24.04 | `ubuntu-noble_amd64.deb` |
| Ubuntu 26.04 | `ubuntu-resolute_amd64.deb` |

**macOS**: open the disk image and drag **athina** to **Applications**. The
app is not notarized by Apple, so the first time you open it macOS refuses
to: press **Done** (or **OK**), open **System Settings > Privacy &
Security**, press **Open Anyway** next to the message about athina and
confirm with your password. From then on athina opens directly.

**Windows**: open the installer. It is not signed, so Windows may say that
it protected your PC: press **More info**, then **Run anyway**. Install
athina for yourself (no administrator needed) or for everyone; it is then in
the **Start** menu.

**Debian and Ubuntu**: in the folder you downloaded the package to, install
it with apt, which also installs the system libraries athina needs:

```bash
sudo apt install ./athina_*_amd64.deb
```

More on the app, its updates and how to remove it: the manual's page on the
[standalone app](https://evangelosgolias.github.io/pyathina/standalone_app.html).

## Install with pip

On any computer with Python 3.10 or later, a Mac with an Intel processor
or another Linux included:

```bash
pip install pyathina
pyathina
```

## Documentation

The [manual](https://evangelosgolias.github.io/pyathina/) explains what
athina does and how: start with [Getting
started](https://evangelosgolias.github.io/pyathina/getting_started.html).
[What's new](https://evangelosgolias.github.io/pyathina/whats_new.html)
lists the changes in each release.

## What athina does

- [Import](https://evangelosgolias.github.io/pyathina/basics/importing.html)
  of images, stacks and spectra, and a [Data
  Browser](https://evangelosgolias.github.io/pyathina/basics/data_browser.html)
  to organise them
- [Contrast, zoom and regions](https://evangelosgolias.github.io/pyathina/basics/image_window.html);
  [z](https://evangelosgolias.github.io/pyathina/basics/z_profile.html),
  [line](https://evangelosgolias.github.io/pyathina/basics/line_profile.html)
  and [plane](https://evangelosgolias.github.io/pyathina/basics/plane_profile.html)
  profiles
- [Drift correction and other operations](https://evangelosgolias.github.io/pyathina/how_to_operations.html),
  [XMCD and XMLD](https://evangelosgolias.github.io/pyathina/basics/xmcd.html),
  [sum rules](https://evangelosgolias.github.io/pyathina/how_to_sum_rules.html)
- [XPS and XAS peak fitting](https://evangelosgolias.github.io/pyathina/how_to_peak_fitting.html),
  [STXM](https://evangelosgolias.github.io/pyathina/how_to_stxm.html),
  [spectral PCA](https://evangelosgolias.github.io/pyathina/how_to_spectral_pca.html),
  [element composites](https://evangelosgolias.github.io/pyathina/how_to_rgb_composite.html)
- [Scripting](https://evangelosgolias.github.io/pyathina/scripting.html): a
  Python console with Igor Pro emulation, Jupyter and a command line
- [Saving](https://evangelosgolias.github.io/pyathina/basics/saving.html)
  experiments, with autosave and the
  [history](https://evangelosgolias.github.io/pyathina/provenance.html) of
  every dataset

## Source

On [GitHub](https://github.com/evangelosgolias/pyathina) and
[GitLab](https://gitlab.com/evangelosgolias/pyathina). To run athina from a
checkout:

```bash
pip install -r requirements.txt
python -m pyathina
```

Building the manual and the app: the manual's [program
reference](https://evangelosgolias.github.io/pyathina/program_reference.html)
and [standalone
app](https://evangelosgolias.github.io/pyathina/standalone_app.html#build-the-app)
pages.

## License

athina is free software: you can redistribute it and/or modify it under the
terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version.

athina is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the [GNU General Public
License](https://github.com/evangelosgolias/pyathina/blob/main/LICENSE) for
more details.

Copyright (C) 2026 Evangelos Golias and athina contributors.
