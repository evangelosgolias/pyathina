# athina

athina is a lightweight PyQt6 + pyqtgraph skeleton for **P**hoto**E**mission **E**lectron **M**icroscopy image processing workflows.
athina is a Python version of the in-house developed athina package for Igor Pro (see https://gitlab.com/evangelosgolias/athina).
It installs as the Python package `pyathina`, which also names the command.

## Install

The app, with its own Python and nothing else to install, for Macs with Apple
silicon, Windows, Debian and Ubuntu: open the newest of [athina's releases on
GitHub](https://github.com/evangelosgolias/pyathina/releases) and pick the
file for your computer under **Assets** ([how to
install it](https://evangelosgolias.gitlab.io/pyathina/standalone_app.html)).
It updates itself.

Or with pip:

```bash
pip install pyathina
```

For development from a source checkout, install the local requirements with:

```bash
pip install -r requirements.txt
```

## Run

Any of these should work from the extracted project folder:

```bash
python -m pyathina.main
```

```bash
python -m pyathina
```

```bash
python run_pyathina.py
```

## Documentation

See https://evangelosgolias.gitlab.io/pyathina/

Start with [Getting started](docs/getting_started.rst) and the short
[Basics](docs/index.rst) pages, then use [More tasks](docs/user_guide.rst) for recipes and
[Understand your data](docs/data_essentials.rst) for calibration and data types.
The [Program reference](docs/program_reference.rst) contains detailed controls,
analysis conventions, metadata, file formats, and scripting information.

## Python scripting, Jupyter, and CLI

The **Utilities > Scripting > Python console** menu opens a live console on the
experiment. Datasets in the current data folder are available by name and
assignments are stored (`w3 = w1 - w2`). A switch chooses plain **Python** (the
default) or **Igor Pro emulation**, which follows Igor's command line: wave
assignments with `p q r`/`x y z` and subranges (`img = stack[p][q][10]`),
operations with flags (`Make/O/N=(100,100) w`, `SetScale`, `WaveStats`,
`ImageStats/BEAM`, `ImageTransform`…), Igor's functions, operators, strings
and data folder paths. The console also has:

- `session`: the current `PyAthinaSession`
- `data`: defensive xarray copies of experiment datasets
- `np`: NumPy
- `xr`: xarray

Examples:

```python
session.list()
image = data["root/source"]
result = session.apply(
    "bin",
    "root/source",
    name="source binned",
    z=1,
    y=2,
    x=2,
)
session.add(image.mean("z"), name="mean image", sources=["root/source"])
```

Datasets are changed only through explicit `session.add()` and
`session.apply()` calls. Derived datasets record their source IDs and browser
paths, operation, parameters, timestamp, interface, and athina version.

Optional Jupyter support is installed with:

```bash
pip install -r requirements-jupyter.txt
```

Then choose **Utilities > Scripting > Start Jupyter kernel**. athina copies a connection
command to the clipboard and exposes the same live namespace to the kernel.

The standalone CLI works without launching Qt:

```bash
python -m pyathina cli new experiment.h5
python -m pyathina cli import experiment.h5 image.npy
python -m pyathina cli list experiment.h5
python -m pyathina cli apply experiment.h5 bin image \
  --name image_binned --param z=1 --param y=2 --param x=2
python -m pyathina cli info experiment.h5 image_binned
```

Use `python -m pyathina cli operations` to list available operations.

If you `cd` into the `pyathina/` subfolder itself, you can also run:

```bash
python main.py
```


## Alignment modes

- **Correlation**: normalized spatial cross-correlation with sub-pixel peak refinement.
- **Phase correlation**: translation-only drift correction with sub-pixel shift estimation.
- **Image registration**: ECC-based registration on the ROI, with the estimated transform applied to the full image.
  - default: sub-pixel translation
  - optional: rotation
  - optional: scale
  - optional: skew

When scale or skew is enabled, the registration model becomes affine.


## Z profile improvements

- live ROI-driven z-profile updates while moving or resizing the ROI
- standalone popup plot window
- plot styling controls (grid, markers, line width)
- export z-profile as TXT (x, y columns)
- export plot as PNG


## Line profile

- Click **Line profile using line ROI**.
- Then press and drag on the image to draw the line.
- The popup profile updates when you move the line endpoints or change stack layer with the slider.
- The profile width is controlled by **Profile width (px)** in the Profiles dock.
- Saved z, line, and plane profiles receive a persistent color-linked
  acquisition annotation. The exact rectangular ROI or line-width band can
  be redrawn on the source image from the saved profile window, the plane
  profile window, or **Show acquisition geometry** in the Data Browser.
- Saving does not recolor the live profiler. Use **All saved** in a saved profile window
  to compare the saved colored regions on the source image with their
  matching line, z, and plane profile results.


## Xarray-backed import and axis metadata

The stack import layer creates an `xarray.DataArray` with dims `(z, y, x)`.

No sample data or synthetic coordinate ranges are enabled by default.
When file metadata is missing, athina falls back to:

- `x`: pixel index (`0 .. nx-1`)
- `y`: pixel index (`0 .. ny-1`)
- `z`: layer index (`0 .. nz-1`)

HDF5 metadata parsing helpers are included, but the final mapping of file metadata into domain-specific xarray attrs is intentionally left as a placeholder for user customization.

## 4D data (chunks)

A series of stacks, one per time step, temperature or field, is a 4D dataset
with dims `(t, z, y, x)`: one 3D stack per chunk (Igor's fourth dimension).
It loads from HDF5, NumPy, TIFF hyperstacks and Igor waves, or is made from
stacks with **Combine into 4D…** in the Data Browser. The image window gets a
**Chunk** slider above the layer slider; every stack tool works on the chunk
shown, or on every chunk with **All chunks**. The **4D data processing**
panel (**Operations > 4D data processing**) extracts, splits, removes and
swaps chunks, averages them, and plots the t profile and t–z map of a
region. Large 4D files (1 GB or more)
are read on demand instead of loaded into memory. See the manual's *4D data*
page.

For 3D datasets, **Image operations > Rotate axes** supports every permutation
of X, Y, and Z. The selected original axes become the new displayed X, Y, and
layer Z axes, while coordinate values, labels, units, source information, and
the axis-operation history are retained. Original per-layer metadata is
archived in the operation record when the layer axis changes.

The **Explore** operations tab, also available as an individual panel,
contains **Save view**, **Apply view**, **Apply view to all**, and
**Linked view**. Linked view pairs the active image window with another
displayed window using matching X/Y axis units. Zooming or panning either
window immediately applies the same calibrated view range to its partner.
Holding Shift while moving the mouse over either image displays a hollow red
circle at the same physical axis position in the linked window. Activate
either linked window and press **Unlink view** to end the comparison.

Interactive XMCD includes a **Stats** panel with average, standard
deviation, and RMS values for W1, factor-scaled W2, and XMCD, plus their
average-intensity ratio. Statistics follow factor and keyboard-drift updates
and automatically use only the rectangular ROI while one is active. The
statistics snapshot and ROI bounds are stored when the XMCD result is saved.

The same panel has compact display controls for histogram visibility,
mean ± 3σ contrast locking, aspect ratio, and tight display. **Show sum** opens
a live auxiliary `(W1 + W2)` view. The experimental **Warp** workflow uses
three cursor pairs to affine-warp the private W2 working copy against W1 and
updates the XMCD calculation interactively.

The XMC(L)D tab also provides two single-stack averaging operations:

- **Split stack XMCD** divides the layers sequentially into two parts, averages
  each part, and calculates `(W1-W2)/(W1+W2)`. For odd stack lengths, the first
  part receives the extra layer.
- **XMCD using random sample** averages two samples of `N` layers. The samples
  are disjoint when `N <= layers/2`; above that limit they are independently
  sampled and necessarily overlap.

Both operations store the exact layer indices, calibrated Z values, source
dataset, and formula. Random sampling additionally records its seed, sampling
mode, and overlap so the result can be reproduced.

Every image display window has **Save image** and **Copy image** controls.
Saving exports the currently displayed layer as rendered, including physical
axes, histogram/color scale, ROIs, profile markings, and saved annotations.
The dialog selects the filename, directory, format, and resolution in DPI
(300 DPI by default); TIFF is the default, with PNG, JPEG, and WebP also
available. Copying
places the same high-resolution rendered view on the system clipboard for
direct pasting into applications such as PowerPoint.

**Cmd+C** (macOS) or **Ctrl+C** (Windows/Linux) copies a figure from the
front window, axes included, in every athina graph or image window:
image displays, line/Z/XPS/saved profiles, the plane profile, XMLD
inspection, spectral PCA, and the analysis tools. In windows with several
graphs it copies the one under the mouse pointer (or, failing that, the
focused or largest one). Figures are rendered at least 1600 px wide so they
stay sharp when enlarged on a slide. In text fields the shortcut keeps its
usual meaning of copying the selected text.

The main **File > Export > Image/stack...** command exports dataset values rather
than the annotated display. For an entire stack it offers multi-image TIFF,
multi-page PDF, animated GIF, and animated WebP. For a single image it also
offers PNG, JPEG, and BMP. The dialog includes a DPI setting. TIFF retains the
original numerical values, coordinates, and metadata; rendered formats use a
common grayscale normalization and receive a JSON metadata sidecar.

**XMC(L)D > Fit XMLD map** fits every pixel of an angular image stack in a
background job using multiple worker threads. The default model is
`K0 + K1*sin(2*(x + K2))` with default constraints `K1 > 1e-3`,
`-pi/2 < K2 <= pi/2`: the XMLD signal repeats every 180 degrees, so `K2`
covers every orientation within -90 to 90 degrees. Both the expression and Igor-style
`ATH_Constraints` are editable. Fitting uses one standard data-derived
initial vector with `K2=0` by default. **Multiple initial values** enables a
comma-separated list of alternate K2 starts and keeps the lowest chi-square.
For the sine default, its cosine form `K0 + K1*cos(2*(x + K2))`, the
`sin(2*x + K2)`/`cos(2*x + K2)` forms, or any equivalent spelling,
every pixel is solved exactly by linear least
squares, since each equals `K0 + A*cos(2x) + B*sin(2x)`. Pixels with missing
samples use their finite samples, and when the amplitude would violate the
`K1` bounds the fit is solved exactly on that bound. This returns the global
constrained chi-square minimum and fits a 1024 x 1024 map in under a second.
Pixels with fewer than three usable samples, and any other fit expression,
use the iterative fitter. The number of exactly solved pixels is recorded in
the output metadata, and a summary line is written to the athina log. Press
**Abort** in the progress dialog to stop a running fit; no maps are created.
The operation creates linked offset,
amplitude, phase, chi-square, and success maps, records the source dataset and
complete fit configuration in each output. Open the inspection window with
**Inspect XMLD fit**; it shows the saved `<name>_xmld_phase` map, named in
its header, with the cyclic `twilight_shifted` colormap over -90 to 90 deg
(adjustable with **Hist**). Click or drag the crosshair on it to compare the measured angular
profile with its fitted curve and coefficients. **Inspect XMLD fit**, beside
the fitting button, reopens this view independently from either the selected
source stack or any selected linked fit map. With no unambiguous selection,
athina prompts for one of the saved fits.

### Spectral PCA and clusters

**Operations > Spectral PCA / clusters** opens a MANTiS-style explorer
with eigenimages, eigenspectra, scree and cumulative-fraction plots. Choose
significant components, save reconstruction/residual stacks, and classify pixels
using reproducible k-means with optional first-component exclusion. Signal
preparation is explicit: as supplied, per-pixel mean normalization, or optical
density using a captured ROI or loaded I0 spectrum. Results preserve physical
coordinates and snapshot provenance. See the spectral PCA documentation for
the uncentered default, input requirements and current limitations.

### Igor Pro experiments

**Browse experiment** also opens Igor Pro `.h5xp` experiments and packed
`.pxp` experiments in a separate read-only tree. Numeric waves can be
dragged, individually or by data folder, into the main Data Browser; from a
`.pxp`, 1D waves come as profiles, and text, complex and empty waves are left
out (the status bar says how many).

Igor wave dimensions are converted from `(x, y[, z[, t]])` to athina's
`([t,] z, y, x)` representation. Dimension scaling, units, labels, wave notes,
and available HDF5 attributes are retained in the xarray coordinates and
`igor_wave` metadata.
Commented debug snippets remain in the codebase so synthetic data can be re-enabled temporarily when needed.

## Elmitec / UView DAT import

Elmitec `.dat` images and stacks can be opened directly. The reader translates
the supplied UView C++ layout and Elmitec's File Formats specification. It
supports file-header versions 5 and newer, including the version-9 fixed image
offset at byte 16384, and imports:

- 16-bit image data, normalized internally to `(z, y, x)`
- file and per-image headers
- timestamps, processing state, rotation, markup blocks, and recipe bytes
- known LEEM parameters, units, exposure, FOV, stage positions, gauges, and spin

Unknown variable-length LEEM tags are retained as raw bytes with a parser warning
instead of being guessed. If a stack contains a varying Start Voltage or Energy
field, it is used as the z coordinate. When readable FOV metadata is present,
both spatial axes run linearly from `0` to FOV in micrometres. If FOV cannot be
read, x runs from `0` to image width and y from `0` to image height in pixels.

Files and folders can also be dragged from Finder onto the Data Browser.
The Import window (**Import** in the Data Browser, or **Operations > Import...**)
supports selecting multiple files or a folder of `.dat` files.
Double-clicking a folder in the Import window immediately loads all `.dat` files in
that folder as one `(z, y, x)` stack. DAT folder stacks use the folder name;
duplicate dataset names in the current data folder receive `_0`, `_1`, ...
suffixes. DAT stacks also store a `LoadedData` xarray attribute containing the
ordered `(index, filepath)` list used to build the stack.

## Experiment browser

athina now uses two compact control windows:

- The **Data Browser** window holds the experiment tree; file loading opens
  in a separate **Import** window.
- The separate **Image Processing** window contains **Profilers** and
  **Drift** tabs.

Right-click a dataset to display it in an independent image window or remove it
from the experiment. Display windows include stack navigation, histogram
contrast controls, and the pyqtgraph colormap menu. Profiler and drift
operations always apply to the image window most recently brought to the
foreground. Drift correction includes a **Use ROI** option that estimates the
transform from the active image's rectangular ROI before applying it to the
complete stack.

The Data Browser tab can create experiment data folders, mark a selected folder
as the current data folder, and load new datasets into that current folder. A
red marker identifies the current data folder; the browser status marker turns
yellow when that folder is hidden inside a collapsed branch. Folder removal asks
for confirmation when contents would be removed. Dataset actions include
metadata display and linear x/y/z scaling with editable labels and units.

Drag a dataset row onto a folder row to move it into that data folder. The File
menu provides **Open Experiment**, **Save Experiment**, and **Save Experiment
As** actions. An athina HDF5 experiment stores the complete folder tree,
current data folder, current and original stack data, xarray coordinates, axis
labels and units, source paths, dataset types, and xarray metadata. Changes made
after opening remain in memory until the experiment is saved again.

## Multi-core alignment and headless cluster use

The alignment backend runs frames in parallel on multiple worker threads (NumPy, SciPy and OpenCV release the GIL for the heavy work).

- The GUI defaults **Worker threads** to all CPUs available to athina. Set it to `1` for serial alignment.
- For headless cluster jobs, use:

```bash
python -m pyathina.batch_align input.h5 aligned_stack.tif \
  --dataset-path /root/entry/instrument/tvips/data \
  --workers 8 \
  --reference-index 0 \
  --method image_registration \
  --auto-roi \
  --auto-roi-count 5 \
  --reference-mode frame_to_frame_cumulative
```

The CLI supports `--method correlation`, `--method phase_correlation`,
`--method image_registration`, and `--method feature_registration`. Add
`--auto-roi` to let athina choose and robustly combine several feature-rich
ROIs automatically, or pass `--roi X Y W H` to keep using a specific pixel ROI.
Its worker count also defaults to all available CPUs.

## License

athina is free software: you can redistribute it and/or modify it under the
terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version.

athina is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the [GNU General Public License](LICENSE) for more
details.

Copyright (C) 2026 Evangelos Golias and athina contributors.
