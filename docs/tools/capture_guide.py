"""Render real Qt interfaces with synthetic data and vector callout overlays.

Run from the repository root: .venv/bin/python docs/tools/capture_guide.py
Uses offscreen Qt and isolated preferences; never opens a user's experiment.
"""
import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import base64
import html
import textwrap
import tempfile
import numpy as np
import xarray as xr
from PyQt6.QtCore import QPoint, QPointF
from PyQt6.QtWidgets import QApplication
from PyQt6.QtTest import QTest
from pyAthina.settings import use_isolated_settings
use_isolated_settings()
from pyAthina.app import MainWindow
from pyAthina.models import ImageStack

OUT = Path(__file__).resolve().parents[1] / '_static' / 'guide'
OUT.mkdir(parents=True, exist_ok=True)
app = QApplication([])
app.setStyle('Fusion')
window = MainWindow()
window._suppress_close_save_prompt = True
window.resize(620, 720)
window.show()

def settle():
    QTest.qWait(350)
    for _ in range(12):
        app.processEvents()

def capture(name, widget, title, notes):
    """Keep PNG capture unchanged; add arrows and labels in an SVG wrapper."""
    settle()
    png = OUT / (name + '.png')
    widget.grab().save(str(png))
    w, h = widget.width(), widget.height()
    top, side = 64, 335
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w+side}" height="{h+top+32}" viewBox="0 0 {w+side} {h+top+32}">',
           '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8" fill="#c04b13"/></marker></defs>',
           '<rect width="100%" height="100%" fill="#f5f7fa"/>',
           f'<text x="20" y="29" font-family="Arial,sans-serif" font-size="21" font-weight="bold" fill="#172c44">{html.escape(title)}</text>',
           '<text x="20" y="49" font-family="Arial,sans-serif" font-size="12" fill="#526277">Real pyAthina interface · synthetic example data · platform appearance may vary</text>',
           f'<image x="0" y="{top}" width="{w}" height="{h}" href="data:image/png;base64,{base64.b64encode(png.read_bytes()).decode()}"/>']
    for i, (target, heading, body) in enumerate(notes, 1):
        point = target if isinstance(target, QPoint) else target.mapTo(widget, QPoint(target.width()-14, 2))
        x, y = point.x(), point.y()+top
        if not (0 <= point.x() <= w and 0 <= point.y() <= h):
            raise ValueError(f'{name}: hidden/outside callout {heading}: {point}')
        ly = top+35+(i-1)*max(105, min(140, (h-40)//len(notes)))
        lx = w+26
        svg.extend([f'<path d="M{lx-8},{ly} L{w+9},{ly} L{x+17},{y}" fill="none" stroke="#c04b13" stroke-width="2" marker-end="url(#arrow)"/>',
                    f'<circle cx="{x}" cy="{y}" r="12" fill="#172c44" stroke="white" stroke-width="2"/>',
                    f'<text x="{x}" y="{y+4}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12" font-weight="bold" fill="white">{i}</text>',
                    f'<text x="{lx}" y="{ly+4}" font-family="Arial,sans-serif" font-size="15" font-weight="bold" fill="#172c44">{i}. {html.escape(heading)}</text>'])
        for j, line in enumerate(textwrap.wrap(body, 35)):
            svg.append(f'<text x="{lx}" y="{ly+27+j*18}" font-family="Arial,sans-serif" font-size="13" fill="#33465c">{html.escape(line)}</text>')
    svg.append('</svg>')
    (OUT/(name+'.svg')).write_text('\n'.join(svg))

# An energy-dependent domain pattern, explicitly synthetic rather than a measurement.
y, x = np.mgrid[-1:1:180j, -1:1:240j]
energy = np.linspace(700, 720, 21)
domains = np.tanh(6*np.sin(9*x+3*np.sin(5*y)))
peak = np.exp(-((energy-709)/2)**2)
values = np.asarray([100 + 22*domains*p + 8*np.cos(8*y) + 3*x for p in peak], dtype=np.float32)
array = xr.DataArray(values, dims=('z','y','x'), coords={'z':energy,'y':np.linspace(0,15,180),'x':np.linspace(0,20,240)})
for axis, label, unit in [('x','X','µm'),('y','Y','µm'),('z','Photon energy','eV')]:
    array.coords[axis].attrs.update(long_name=label, units=unit)
source = ImageStack.from_xarray(array, name='Synthetic energy stack')
item_id = window.add_stack_to_experiment(source)
b = window.workspace
with tempfile.TemporaryDirectory(prefix='pyathina-guide-', dir='/private/tmp') as folder:
    for i in range(3):
        np.save(Path(folder)/f'demo-{i+1:02}.npy', values[i])
    b.set_root_path(folder)
    b.import_window.resize(620, 720)
    b.show_import_window()
    settle()
    capture('loader', b.import_window, '1 · Import images or build a stack', [
        (b.btn_set_root, 'Choose a folder', 'Set the disk folder to browse. This is separate from your experiment folders.'),
        (b.file_tree, 'Select source files', 'Choose one file, or select several compatible files together.'),
        (b.btn_load_selected, 'Load separately', 'Load makes separate datasets. Load as stack combines the selected files into layers.'),
        (b.btn_browse_experiment, 'Reuse an experiment', 'Browse another experiment and drag its datasets into your current project.')])

b.import_window.close()
b.btn_details.click()
settle()
capture('browser', window, '2 · Inspect and organise loaded data', [
    (b.current_folder_status, 'Destination folder', 'New imports go into the current data folder.'),
    (b.data_tree, 'Your experiment', 'Select to inspect; fast double-click to display. Slow double-click renames.'),
    (b.details_tabs, 'Check the data', 'Preview shows appearance. Inspector checks axes and units; History checks processing.'),
    (b.btn_details, 'Show details', 'Toggle this panel while you work. Browser actions provide scaling and organisation.')])
window.display_experiment_item(item_id)
d = window.stack_display_windows[item_id]
d.resize(850, 640)
d.set_frame(9)
d.btn_hist.click()
d.viewer._set_line_roi_points(QPointF(3,4), QPointF(16,11))
d.viewer.set_line_profile_defined(True)
settle()
capture('image-profile', d, '3 · Explore an image and place a profile line', [
    (d.btn_auto_contrast, 'Set contrast', 'Auto uses the view or active rectangle; µ±3σ uses mean and spread.'),
    (d.btn_hist, 'Inspect intensity limits', 'Hist reveals the colour scale and numeric limits. Lock holds contrast across layers.'),
    (QPoint(420,350), 'Position the sampling line', 'Draw a line in Profiler, then drag its body or endpoints over the feature.'),
    (d.btn_copy_display, 'Copy a figure', 'Copy includes axes and visible annotations. Save the experiment separately.')])
window.processing_window.resize(580, 470)
window.processing_window.show()
window.processing.select_tab('profilers')
settle()
p = window.processing
capture('profiler', window.processing_window, '4 · Choose a geometry and extract a curve', [
    (p.lbl_profile_target, 'Confirm the source', 'Activate the intended image and verify this target before sampling.'),
    (p.draw_shape_buttons['line'], 'Draw a line or area', 'Use a line for spatial profiles; an area for a spectrum through layers.'),
    (p.btn_z_profile, 'Spectrum through a stack', 'Plot z-profile samples one mean or sum per layer through your area.'),
    (p.btn_line_profile, 'Spatial or plane profile', 'Plot line profile samples distance. Plot plane profile samples distance versus Z.')])
window.processing_window.resize(580, 790)
window.processing.select_tab('drift')
settle()
capture('drift', window.processing_window, '5 · Align a stack before comparing layers', [
    (p.btn_align, 'Run drift correction', 'Choose a method and reference first. Check registration by stepping through the result.'),
    (p.btn_auto_align, 'Automatic ROI selection', 'Auto drift correction uses automatically selected stable regions.'),
    (p.btn_manual_drift, 'Manual alignment', 'Enable manual drift, place a cursor on a feature, then set its anchor.'),
    (p.btn_restore, 'Recover a backup', 'Restore is available when the operation has created a backup. It is not a full undo history.')])
window._set_active_window(item_id, d)
window.launch_line_profile_shortcut()
settle()
curve = window.line_profile_window
curve.resize(820, 540)
curve.show()
capture('profile-result', curve, '6 · Inspect the curve and save the measurement', [
    (curve.spin_profile_width, 'Choose sampling width', 'Average across a wider strip to reduce noise; check that nearby features stay separate.'),
    (QPoint(410,300), 'Inspect the extracted curve', 'The horizontal axis is distance along the line; intensity follows the sampled image.'),
    (curve.btn_measure, 'Measure differences', 'Measure enables two cursors for coordinate and intensity differences.'),
    (curve.btn_save_profile, 'Keep the result', 'Save stores the curve and source geometry. Then save the experiment to persist them.')])
print('Wrote guide screenshots to', OUT, flush=True)
os._exit(0)
