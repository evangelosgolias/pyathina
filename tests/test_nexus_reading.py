"""NeXus files of others: what they call their data comes first, with its
axes, units and what is known of the measurement; the rest stays reachable."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import h5py
import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt

from pyathina.console_steps import load
from pyathina.example_experiment import fill
from pyathina.experiment import Experiment
from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog
from pyathina.hdf5_profile_guess import guess_import_profile
from pyathina.hdf5_reading import h5_get, h5_text, visit_h5_items
from pyathina.igor_io import load_browsable_experiment
from pyathina.image_operations import average_layers
from pyathina.io import (
    IMPORT_NOTE_KEY,
    import_remarks,
    list_h5_datasets,
    load_all_from_h5,
    load_h5_dataset,
    load_stack_auto,
    load_stack_from_h5,
    load_stacks_from_files,
)
from pyathina.models import ImageStack
from pyathina.nexus_reading import Contents
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from pyathina.source_files import source_data_paths
from pyathina.tiff_export import export_image_item_tiff
from pyathina.xpsprofile import metadata_number, photon_energy_from_metadata
from tests import nexus_files as nx
from tests.cloud_drive import CloudDrive
from tests.main_window_case import MainWindowTestCase
from tests.nexus_rules import broken_rules


def not_said(axes: str, which: str, how: str = "numbered") -> str:
    """What the status bar adds for axes that the file does not make clear."""
    return f"; {axes} axis {how}: the file does not say {which} is its axis"


class NexusFileCase(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name).resolve()
        self.path = self.folder / "scan.nxs"

    def loaded(self) -> list:
        """What Load makes of the file."""
        return load_all_from_h5(self.path, everything=False)

    def data_group(self, **attrs):
        """A file with one entry and its NXdata ``data``, to be filled."""
        h5 = h5py.File(self.path, "w")
        self.addCleanup(h5.close)
        return h5, nx.group(nx.entry(h5), "data", "NXdata", **attrs)

    def labels(self, data) -> list[str]:
        array = getattr(data, "data_array", data)
        return [f"{array[dim].attrs['long_name']} [{array[dim].attrs['units']}]" for dim in array.dims]


class DefinitionTests(NexusFileCase):
    def test_xps(self) -> None:
        nx.nxxps(self.path)
        spectrum, errors = self.loaded()
        self.assertIsInstance(spectrum, xr.DataArray)
        self.assertEqual((spectrum.name, errors.name), ("scan", "scan_errors"))
        self.assertEqual(self.labels(spectrum), ["Binding energy [eV]"])
        np.testing.assert_array_equal(spectrum.x.values, nx.ENERGY)
        np.testing.assert_array_equal(spectrum.values, nx.COUNTS)
        np.testing.assert_array_equal(errors.values, np.sqrt(nx.COUNTS))
        self.assertEqual((spectrum.attrs["long_name"], spectrum.attrs["units"]), ("Intensity", "counts_per_second"))
        self.assertEqual(photon_energy_from_metadata(spectrum.attrs), 1486.6)
        self.assertEqual(metadata_number(spectrum.attrs, ("Work Function",)), 4.5)
        self.assertEqual(spectrum.attrs["timestamp"]["value"], nx.START)
        self.assertEqual(spectrum.attrs["nexus_definition"], "NXxps")
        self.assertEqual(spectrum.attrs["user_metadata"]["sample"]["value"], "Fe on Co")
        self.assertEqual(spectrum.attrs["h5_scalar_and_string_items"]["/fe2p/method"], "XPS")
        # The fit, the transmission function and the raw images.
        self.assertIn("3 other array(s)", import_remarks([spectrum]))

    def test_arpes(self) -> None:
        values = nx.nxmpes_arpes(self.path)
        [stack] = self.loaded()
        # The layers are the energies.
        self.assertEqual(self.labels(stack), ["Kinetic energy [eV]", "Tilt [deg]", "angular0 [deg]"])
        np.testing.assert_allclose(stack.data, np.moveaxis(values, 2, 0), rtol=1e-6)
        z, y, x = np.unravel_index(stack.data.argmax(), stack.data.shape)
        self.assertEqual((stack.z_coords[z], stack.y_coords[y], stack.x_coords[x]), (98.5, 0.5, -1.0))
        self.assertEqual(photon_energy_from_metadata(stack.data_array.attrs, (3, 13)), 105.0)

    def test_xas(self) -> None:
        nx.nxxas(self.path)
        [spectrum] = self.loaded()
        self.assertEqual(self.labels(spectrum), ["Photon energy [eV]"])
        np.testing.assert_array_equal(spectrum.x.values, nx.PHOTON)
        np.testing.assert_array_equal(spectrum.values, np.arange(31) * 10.0)
        self.assertEqual(spectrum.attrs["long_name"], "absorbed_beam")
        # A list of energies is no photon energy of the spectrum.
        self.assertIsNone(photon_energy_from_metadata(spectrum.attrs))

    def test_stxm(self) -> None:
        values = nx.nxstxm(self.path)
        [stack] = self.loaded()
        np.testing.assert_allclose(stack.data, values, rtol=1e-6)
        self.assertEqual(self.labels(stack), ["Photon energy [eV]", "sample_y [µm]", "sample_x [µm]"])
        np.testing.assert_array_equal(stack.z_coords, [700.0, 705.0, 708.0, 712.0])
        np.testing.assert_array_equal(stack.x_coords, np.arange(6) * 0.25)

    def test_energies_without_a_unit_are_not_taken(self) -> None:
        nx.nxxps(self.path)
        with h5py.File(self.path, "a") as h5:
            del h5["fe2p/instrument/beam_probe/incident_energy"].attrs["units"]
        spectrum = self.loaded()[0]
        self.assertIsNone(photon_energy_from_metadata(spectrum.attrs))
        self.assertIn("/fe2p/instrument/beam_probe/incident_energy", spectrum.attrs["h5_scalar_and_string_items"])

    def test_a_photon_energy_in_kev(self) -> None:
        nx.nxxps(self.path)
        with h5py.File(self.path, "a") as h5:
            h5["fe2p/instrument/beam_probe/incident_energy"][()] = 1.4866
            h5["fe2p/instrument/beam_probe/incident_energy"].attrs["units"] = "keV"
        self.assertAlmostEqual(photon_energy_from_metadata(self.loaded()[0].attrs), 1486.6)

    def test_an_energy_for_each_layer(self) -> None:
        values = nx.nxstxm(self.path)
        with h5py.File(self.path, "a") as h5:
            mono = nx.group(nx.group(h5["entry1"], "instrument", "NXinstrument"), "mono", "NXmonochromator")
            nx.field(mono, "energy", [700.0, 705.0, 708.0, 712.0], "eV")
        [stack] = self.loaded()
        self.assertEqual(len(values), stack.n_images)
        self.assertEqual(photon_energy_from_metadata(stack.data_array.attrs, (2, 4)), 708.0)

    def test_the_light_that_pumps_is_not_the_photon_energy(self) -> None:
        for beams, mono, expected in (
            ({"beam_pump": 1.55}, 640.0, 640.0), ({"beam_pump": 1.55}, None, None), ({"laser": 1.55}, 640.0, 640.0),
            ({"laser": 6.0}, None, 6.0), ({"pump": 1.55, "beam": 640.0}, None, 640.0),
            ({"pump/beam": 1.55}, 640.0, 640.0), ({"beam_pump/optics/beam": 1.55}, None, None),
            ({"laser/beam": 1.55}, 640.0, 640.0), ({"laser/beam": 6.0}, None, 6.0), ({"laser/beam_probe": 6.0}, 640.0, 6.0),
            ({"pump_probe/beam": 640.0}, None, 640.0),
        ):
            with self.subTest(beams=beams, mono=mono):
                h5, data = self.data_group(signal="counts")
                nx.field(data, "counts", np.arange(5.0))
                instrument = nx.group(h5["entry"], "instrument", "NXinstrument")
                for name, energy in beams.items():
                    nx.field(nx.group(instrument, name, "NXbeam"), "incident_energy", energy, "eV")
                if mono:
                    nx.field(nx.group(instrument, "mono", "NXmonochromator"), "energy", mono, "eV")
                h5.close()
                self.assertEqual(photon_energy_from_metadata(self.loaded()[0].attrs), expected)

    def test_the_lines_of_a_source_are_not_the_energies_of_the_layers(self) -> None:
        for weights in (True, False):
            with self.subTest(weights=weights):
                h5, data = self.data_group(signal="counts")
                nx.field(data, "counts", np.ones((2, 4, 5)))
                beam = nx.group(nx.group(h5["entry"], "instrument", "NXinstrument"), "beam", "NXbeam")
                nx.field(beam, "incident_energy", [1486.7, 1486.3], "eV")
                if weights:
                    beam["incident_energy_weights"] = [1.0, 0.5]
                h5.close()
                attrs = self.loaded()[0].data_array.attrs
                expected = [None, None] if weights else [1486.7, 1486.3]
                self.assertEqual([photon_energy_from_metadata(attrs, (layer, 2)) for layer in range(2)], expected)

    def test_energies_without_a_unit_become_the_layers(self) -> None:
        for name in ("energy", "energies"):
            with self.subTest(name=name):
                h5, data = self.data_group(signal="counts", axes=["angle", "tilt", name])
                nx.field(data, "counts", np.ones((5, 6, 7)))
                for field, size in (("angle", 5), ("tilt", 6), (name, 7)):
                    nx.field(data, field, np.arange(float(size)))
                h5.close()
                self.assertEqual(self.labels(self.loaded()[0])[0], f"{name} []")


class WhichDataTests(NexusFileCase):
    def test_the_default_comes_first(self) -> None:
        with nx.writing(self.path) as h5:
            h5.attrs["default"] = "b"
            for name in "abc":
                one = nx.entry(h5, name, title=f"Scan {name}")
                one.attrs["default"] = "plot"
                nx.field(nx.group(one, "counts", "NXdata", signal="data"), "data", np.arange(4.0))
                nx.field(nx.group(one, "plot", "NXdata", signal="data"), "data", np.full((3, 4), ord(name)))
            nx.field(nx.group(h5["a"], "detector", "NXdetector"), "raw", np.ones((9, 30, 40)))
        data = self.loaded()
        names = [one.name for one in data]
        self.assertEqual(
            names,
            ["Scan b_plot", "Scan a_plot", "Scan a_counts", "Scan b_counts", "Scan c_plot", "Scan c_counts"],
        )
        self.assertEqual(load_stack_from_h5(self.path).data[0, 0, 0], ord("b"))  # not the largest

    def test_several_signals(self) -> None:
        h5, data = self.data_group(signal="tey", auxiliary_signals=["tfy", "i0"], axes="energy")
        for name in ("tey", "tfy", "i0", "other"):
            nx.field(data, name, np.arange(5.0))
        nx.field(data, "energy", np.arange(5.0) + 700, "eV")
        h5.close()
        spectra = self.loaded()
        self.assertEqual([one.name for one in spectra], ["scan_tey", "scan_tfy", "scan_i0"])
        self.assertEqual({one.x.values[0] for one in spectra}, {700.0})

    def test_each_entry_has_its_own_values(self) -> None:
        with nx.writing(self.path) as h5:
            for name, photon in (("a", 700.0), ("b", 850.0)):
                one = nx.entry(h5, name)
                nx.photoemission(one, photon)
                nx.field(nx.group(one, "data", "NXdata", signal="data"), "data", np.arange(5.0))
        spectra = self.loaded()
        self.assertEqual([one.name for one in spectra], ["scan_a", "scan_b"])
        self.assertEqual([photon_energy_from_metadata(one.attrs) for one in spectra], [700.0, 850.0])

    def spectrum(self, parent: h5py.Group) -> None:
        nx.field(nx.group(parent, "data", "NXdata", signal="data"), "data", np.arange(5.0))

    def photon_energies(self) -> list:
        return [photon_energy_from_metadata(one.attrs) for one in self.loaded()]

    def test_each_subentry_has_its_own_values(self) -> None:
        with nx.writing(self.path) as h5:
            one = nx.entry(h5, "entry")
            for name, photon in (("al", 1486.6), ("mg", 1253.6), ("without", None)):
                inner = nx.group(one, name, "NXsubentry")
                self.spectrum(inner)
                if photon:
                    nx.photoemission(inner, photon)
        self.assertEqual(self.photon_energies(), [1486.6, 1253.6, None])
        with h5py.File(self.path, "a") as h5:  # what a subentry does not give is that of the entry
            nx.photoemission(h5["entry"], 100.0)
        self.assertEqual(self.photon_energies(), [1486.6, 1253.6, 100.0])

    def test_names_that_would_be_the_same(self) -> None:
        with nx.writing(self.path) as h5:
            one = nx.entry(h5, "entry")
            for side in ("left", "right"):
                self.spectrum(nx.group(one, side, "NXcollection"))
        self.assertEqual([one.name for one in self.loaded()], ["scan_left", "scan_right"])
        with h5py.File(self.path, "a") as h5:
            self.spectrum(nx.group(nx.group(h5["entry"], "instrument", "NXinstrument"), "detector", "NXdetector"))
            self.spectrum(h5["entry"])
        names = [one.name for one in load_all_from_h5(self.path)]
        self.assertEqual(sorted(names), ["scan", "scan_instrument_detector", "scan_left", "scan_right"])

    def test_data_that_a_detector_links_to(self) -> None:
        for soft in (True, False):
            with self.subTest(soft=soft):
                with nx.writing(self.path) as h5:
                    one = nx.entry(h5, "entry")
                    self.spectrum(nx.group(nx.group(one, "analyser", "NXinstrument"), "detector", "NXdetector"))
                    linked = "/entry/analyser/detector/data"
                    one["spectrum"] = h5py.SoftLink(linked) if soft else h5[linked]
                    nx.field(nx.group(one, "zmonitor", "NXdata", signal="i0"), "i0", np.arange(5.0))
                places = [one.attrs["h5_dataset_path"] for one in self.loaded()]
                self.assertEqual(places, ["/entry/spectrum/data", "/entry/zmonitor/i0"])

    def test_data_beside_the_only_subentry(self) -> None:
        with nx.writing(self.path) as h5:
            one = nx.entry(h5, "entry")
            self.spectrum(one)
            nx.photoemission(nx.group(one, "xps", "NXsubentry"), 1486.6)
        self.assertEqual(self.photon_energies(), [1486.6])

    def test_two_monochromators(self) -> None:
        for second, expected in ((700.0, None), (400.0, 400.0)):
            with self.subTest(second=second):
                with nx.writing(self.path) as h5:
                    one = nx.entry(h5, "entry")
                    self.spectrum(one)
                    instrument = nx.group(one, "instrument", "NXinstrument")
                    for name, energy in (("mono_a", 400.0), ("mono_b", second)):
                        nx.field(nx.group(instrument, name, "NXmonochromator"), "energy", energy, "eV")
                self.assertEqual(self.photon_energies(), [expected])

    def test_entries_that_share_their_instrument(self) -> None:
        for soft in (True, False):
            with self.subTest(soft=soft):
                with nx.writing(self.path) as h5:
                    nx.photoemission(nx.entry(h5, "a"), 1253.6)
                    self.spectrum(h5["a"])
                    self.spectrum(nx.entry(h5, "b"))
                    h5["b/instrument"] = h5py.SoftLink("/a/instrument") if soft else h5["a/instrument"]
                self.assertEqual(self.photon_energies(), [1253.6, 1253.6])
                known = self.loaded()[1].attrs["user_metadata"]
                self.assertEqual(known["Work Function"]["path"], "/b/instrument/electronanalyzer/work_function")

    def test_an_instrument_beside_data_without_an_entry(self) -> None:
        with nx.writing(self.path) as h5:
            nx.photoemission(h5, 1253.6)
            self.spectrum(h5)
        self.assertEqual(self.photon_energies(), [1253.6])

    def test_the_other_arrays_have_the_values_of_their_entry(self) -> None:
        nx.many(self.path, 3)
        image = load_stack_from_h5(self.path, "/2.1/detector/image")
        items = image.data_array.attrs["h5_scalar_and_string_items"]
        self.assertEqual((items["/2.1/title"], {path[:5] for path in items}), ("scan 2", {"/2.1/"}))

    def test_scans_are_in_the_order_of_their_numbers(self) -> None:
        nx.many(self.path, 11)
        self.assertEqual([one.name for one in self.loaded()], [f"scan {number}" for number in range(1, 12)])

    def test_browse_shows_the_data_and_then_the_rest(self) -> None:
        nx.nxxps(self.path)
        browsed = load_browsable_experiment(self.path)
        top = [item.name for item in browsed.items(browsed.root_folder_id)]
        self.assertEqual(top, ["scan", "scan_errors"])
        self.assertEqual([folder.name for folder in browsed.folders(browsed.root_folder_id)], ["Other arrays"])
        self.assertEqual(
            sorted(item.name for item in browsed.items()), ["data", "fit_sum", "raw", "scan", "scan_errors"]
        )

    def test_everything(self) -> None:
        nx.nxxps(self.path)
        self.assertEqual(len(load_all_from_h5(self.path)), 5)
        self.assertEqual(
            list_h5_datasets(self.path), ["/fe2p/instrument/electronanalyzer/detector/raw"]
        )

    def test_a_file_without_nxdata_loads_as_before(self) -> None:
        with nx.writing(self.path) as h5:
            nx.entry(h5)["images"] = np.ones((2, 3, 4))
            h5["entry/energy"] = [1.0, 2.0]
        [stack] = self.loaded()
        self.assertEqual(stack.name, "scan.nxs:/entry/images")
        self.assertEqual(self.labels(stack)[0], "layer [index]")
        [item] = load_browsable_experiment(self.path).items()
        self.assertEqual(item.name, "images")

    def test_a_profile_wins(self) -> None:
        values = nx.nxmpes_arpes(self.path)
        profile = guess_import_profile(self.path)
        self.assertEqual(
            [profile["axes"][axis]["path"].rsplit("/")[-1] for axis in "zyx"], ["angular1", "angular0", "energy"]
        )
        stack = load_stack_auto(self.path, import_profile=profile)
        self.assertEqual(stack.data.shape, values.shape)

    def test_the_camera_images_of_tvips_stay_first(self) -> None:
        nx.nxxas(self.path)
        with h5py.File(self.path, "a") as h5:
            h5["entry/instrument/tvips/data"] = np.ones((2, 3, 4))
        self.assertEqual(load_stack_auto(self.path).data.shape, (2, 3, 4))
        self.assertEqual({type(one) for one in self.loaded()}, {ImageStack, xr.DataArray})


class FormTests(NexusFileCase):
    def test_old_forms(self) -> None:
        values = np.arange(12.0).reshape(3, 4)
        for axes in ("rows:columns", "[rows,columns]", "rows,columns"):
            with self.subTest(axes=axes):
                h5, data = self.data_group()
                nx.field(data, "counts", values, signal="1", axes=axes)
                nx.field(data, "dark", values)
                nx.field(data, "rows", [5.0, 6.0, 7.0], "mm")
                nx.field(data, "columns", [1.0, 2.0, 3.0, 4.0], "mm")
                h5.close()
                [stack] = self.loaded()
                self.assertEqual(self.labels(stack)[1:], ["rows [mm]", "columns [mm]"])
                np.testing.assert_array_equal(stack.y_coords, [5.0, 6.0, 7.0])

    def test_further_signals_of_older_files(self) -> None:
        h5, data = self.data_group()
        nx.field(data, "tey", np.arange(5.0), signal=1, axes="energy")
        nx.field(data, "tfy", np.arange(5.0) + 100, signal=2)
        nx.field(data, "energy", np.arange(5.0) + 700, "eV")
        h5.close()
        curves = self.loaded()
        self.assertEqual([one.name for one in curves], ["scan_tey", "scan_tfy"])
        self.assertEqual([(one.values[0], one.x.values[0]) for one in curves], [(0.0, 700.0), (100.0, 700.0)])

    def test_a_signal_that_is_not_in_the_file_is_said(self) -> None:
        h5, data = self.data_group(signal="xmcd")
        nx.field(data, "data", np.arange(5.0))
        h5.close()
        unread: list[str] = []
        self.assertEqual(len(load_all_from_h5(self.path, unread=unread)), 1)
        self.assertEqual(unread, ["scan.nxs:/entry/data/xmcd (the signal by the file, but not in it; data is taken)"])

    def test_a_file_that_is_one_nxdata(self) -> None:
        with h5py.File(self.path, "w") as h5:
            h5.attrs.update({"NX_class": "NXdata", "signal": "counts", "axes": "time"})
            nx.field(h5, "counts", np.arange(4.0))
            nx.field(h5, "time", np.arange(4.0) * 2, "s")
            nx.field(h5, "exposure", 0.5, "s")
        [curve] = self.loaded()
        self.assertEqual((curve.name, self.labels(curve)), ("scan", ["time [s]"]))
        self.assertEqual(curve.attrs["h5_scalar_and_string_items"], {"/exposure": 0.5})
        with self.assertRaisesRegex(ValueError, "it holds spectra and no images"):
            load_stack_auto(self.path)

    def test_no_attributes_at_all(self) -> None:
        h5, data = self.data_group()
        nx.field(data, "image", np.ones((4, 6)))
        nx.field(data, "x", np.arange(6.0) + 1)
        nx.field(data, "y", np.arange(4.0) + 5)
        h5.close()
        [stack] = self.loaded()
        self.assertEqual((stack.y_coords[0], stack.x_coords[0]), (5.0, 1.0))

    def test_fields_that_could_each_be_the_signal(self) -> None:
        h5, data = self.data_group()
        nx.field(data, "a", np.arange(4.0))
        nx.field(data, "b", np.arange(4.0))
        h5.close()
        with self.assertRaisesRegex(ValueError, "No numeric"):
            self.loaded()

    def test_axes_that_do_not_fit(self) -> None:
        h5, data = self.data_group(signal="counts", axes=["z", "y", "x"])
        nx.field(data, "counts", np.ones((2, 3, 4)))
        nx.field(data, "z", [1.0, 2.0, 4.0], "eV")  # edges
        nx.field(data, "y", np.arange(9.0))
        data["x"] = ["a", "b", "c", "d"]
        h5.close()
        [stack] = self.loaded()
        np.testing.assert_array_equal(stack.z_coords, [1.5, 3.0])
        np.testing.assert_array_equal(stack.y_coords, [0.0, 1.0, 2.0])
        said = import_remarks([stack])
        self.assertIn("y axis numbered: /entry/data/y does not give 3 values", said)
        self.assertIn("x axis numbered: /entry/data/x holds no numbers", said)

    def test_axes_are_placed_by_their_indices(self) -> None:
        h5, data = self.data_group(signal="counts", axes=["across", "."], across_indices=1, down_indices=[0])
        nx.field(data, "counts", np.ones((4, 4)))
        nx.field(data, "across", np.arange(4.0) + 10, "mm")
        nx.field(data, "down", np.arange(4.0) + 20, "mm")
        h5.close()
        [stack] = self.loaded()
        self.assertEqual((stack.y_coords[0], stack.x_coords[0]), (20.0, 10.0))

    def test_axes_whose_place_is_not_clear(self) -> None:
        axis = np.arange(4.0) + 10
        for axes, indices in (
            (["across"], {}),  # of a square: along y or along x?
            (["energy", "down", "across"], {}),  # more than there are dimensions
            (["across", "down"], {"across_indices": [0, 1], "down_indices": [0, 1]}),
        ):
            with self.subTest(axes=axes, indices=indices):
                h5, data = self.data_group(signal="counts", axes=axes, **indices)
                nx.field(data, "counts", np.ones((4, 4)))
                nx.field(data, "energy", 700.0, "eV")
                nx.field(data, "across", axis, "mm")
                nx.field(data, "down", axis, "mm")
                h5.close()
                [stack] = self.loaded()
                self.assertEqual((stack.y_coords[0], stack.x_coords[0]), (0.0, 0.0))
                self.assertEqual(import_remarks([stack]), not_said("y, x", "which of across, down"))

    def test_one_axis_that_fits_one_dimension(self) -> None:
        h5, data = self.data_group(signal="counts", axes=["energy"])
        nx.field(data, "counts", np.ones((3, 5)))
        nx.field(data, "energy", np.arange(5.0) + 700, "eV")
        h5.close()
        self.assertEqual(self.labels(self.loaded()[0])[1:], ["y [px]", "energy [eV]"])

    def read(self, shape: tuple[int, ...], lists: dict, **attrs):
        """What Load makes of an array with these lists: each its values, or how
        many (they rise from 10), and in a tuple with its mark axis=n."""
        h5, data = self.data_group(signal="counts", **attrs)
        nx.field(data, "counts", np.arange(float(np.prod(shape))).reshape(shape))
        for name, values in lists.items():
            values, *mark = values if isinstance(values, tuple) else (values,)
            values = np.arange(float(values)) + 10 if isinstance(values, int) else values
            nx.field(data, name, values, "eV" if "energy" in name else "", **({"axis": mark[0]} if mark else {}))
        h5.close()
        [one] = self.loaded()
        return one

    def assert_axes(self, data, *expected: str, said: str = "") -> None:
        """The names of the axes, "" for a numbered one, and what the status bar adds."""
        array = getattr(data, "data_array", data)
        found = [array[dim].attrs["long_name"] if array[dim][0] else "" for dim in array.dims]
        self.assertEqual((found, import_remarks([data])), ([*expected], said))

    def test_old_marks_place_the_axes(self) -> None:
        for shape, lists, expected in (
            ((5, 6), {"x": (5, 1), "y": (6, 2)}, ("x", "y")),
            ((5, 6), {"x": (5, 0), "y": (6, 1)}, ("x", "y")),
            ((3, 6, 6), {"variable": (3, 1), "qx": (6, 2), "qy": (6, 3)}, ("variable", "qx", "qy")),
            ((3, 5, 7), {"variable": (4, 1), "qx": (6, 2), "qy": (8, 3)}, ("variable", "qx", "qy")),  # edges
            # As NXtofraw has it: 1 is the last dimension.
            ((4, 9), {"time": (9, 1), "detector": (4, 2)}, ("detector", "time")),
            ((5, 3, 7), {"two_theta": ([5.0, 3.0, 4.0, 2.0, 1.0], 1), "i0": 5}, ("two_theta", "", "")),
        ):
            with self.subTest(shape=shape, lists=lists):
                stack = self.read(shape, lists)
                self.assert_axes(stack, *("",) * (3 - len(shape)), *expected)
                self.assertEqual(stack.data.reshape(shape).ravel()[-1], np.prod(shape) - 1)

    def test_marks_that_fit_from_the_first_and_from_the_last_dimension(self) -> None:
        for shape, lists, expected, said in (
            ((6, 6), {"y": (6, 1), "x": (6, 2)}, ("", "", ""), not_said("y, x", "which of x, y")),
            ((6, 6), {"tilt": (6, 2)}, ("", "", ""), not_said("y, x", "whether tilt")),
            ((9, 5, 9), {"a": (9, 1), "b": (5, 2), "c": (9, 3)}, ("", "b", ""), not_said("z, x", "which of a, c")),
            # The edges of the bins of the second fit the first, too.
            ((8, 7), {"angle": (8, 1), "energy": (8, 2)}, ("", "", ""), not_said("y, x", "which of angle, energy")),
        ):
            with self.subTest(shape=shape, lists=lists):
                self.assert_axes(self.read(shape, lists), *expected, said=said)

    def test_the_only_energies_that_run_one_way_are_the_axis(self) -> None:
        there_and_back = [700.0, 701.0, 702.0, 701.0, 700.0]
        noisy = [1000.0, 1000.02, 999.99, 1000.01, 1000.03]
        for lists, axis, which in (
            ({"energy": 5}, "energy", ""),
            ({"Binding_Energy": [5.0, 4.0, 3.0, 2.0, 1.0], "pass_energy": [20.0] * 5}, "Binding_Energy", ""),
            ({"kinetic_energy": 5, "photon_energy": [100.0] * 5}, "kinetic_energy", ""),
            ({"kinetic_energy": 5, "hv": noisy}, "kinetic_energy", "which of hv, kinetic_energy"),
            ({"mono": 5, "time": 5, "i0": noisy}, "mono", "which of i0, mono, time"),
            ({"kinetic_energy": 5, "photon_energy": 5}, "", "which of kinetic_energy, photon_energy"),
            ({"energy": there_and_back}, "", "whether energy"),
            ({"energy": there_and_back, "time": 5}, "", "which of energy, time"),
            ({"energy": 6, "time": 5}, "", "which of energy, time"),  # the edges of the bins
            ({"energy_step": 5}, "", "whether energy_step"),  # no name of energies
        ):
            for more in ((), (3, 8)):
                with self.subTest(lists=lists, more=more):
                    said = which and not_said("z" if more else "x", which, f"is {axis}" if axis else "numbered")
                    self.assert_axes(self.read((5, *more), lists), axis, *("",) * len(more), said=said)

    def test_without_energies_the_only_list_is_the_axis_when_it_has_the_name_of_one(self) -> None:
        for lists, axis, which in (
            ({"delay": 5}, "delay", ""), ({"sample_y": 5}, "sample_y", ""),
            ({"time": 5, "pass_energy": [20.0] * 5, "time_errors": 5}, "time", ""),
            ({"exposure": 5}, "", "whether exposure"), ({"two_theta": 5}, "", "whether two_theta"),
            ({"delay": 5, "time": 5}, "", "which of delay, time"),
            ({"field": [1.0, 2.0, 3.0, 2.0, 1.0], "time": 5}, "", "which of field, time"),
            ({"field": [1.0, 2.0, 3.0, 2.0, 1.0]}, "", "whether field"),
            ({"angle": 5, "angle_edges": 6}, "", "which of angle, angle_edges"),
            ({"b": 5, "a": 5, "d": 5, "c": 5}, "", "which of a, b, c, …"),
        ):
            with self.subTest(lists=lists):
                self.assert_axes(self.read((5,), lists), axis, said=which and not_said("x", which))

    def test_the_axes_of_color_images(self) -> None:
        for axes in (["y", "x"], ["y", "x", "color"]):
            with self.subTest(axes=axes):
                h5, data = self.data_group(signal="counts", axes=axes)
                nx.field(data, "counts", np.ones((8, 8, 3)), interpretation="rgb-image")
                for name in "yx":
                    nx.field(data, name, np.arange(8.0) + 10)
                h5.close()
                self.assert_axes(self.loaded()[0], "", "y", "x")

    def test_a_list_that_can_belong_to_two_dimensions_is_no_axis(self) -> None:
        for shape, lists, expected, said in (
            ((6, 9, 12), {"energy": 6, "y": 9, "x": 12}, ("energy", "y", "x"), ""),
            ((9, 12, 6), {"energy": 6, "y": 9, "x": 12}, ("energy", "y", "x"), ""),  # the layers are the energies
            ((6, 9, 9), {"energy": 6, "y": 9, "x": 9}, ("energy", "", ""), not_said("y, x", "which of x, y")),
            ((9, 9, 6), {"y": 9, "kx": 9, "energy": 6}, ("energy", "", ""), not_said("y, x", "which of kx, y")),
            ((9, 5, 9), {"energy": 9}, ("", "", ""), not_said("z, x", "whether energy")),
            # The edges of the bins of 40 angles and of 39 energies.
            ((40, 39), {"angle": 41, "energy": 40}, ("", "", ""),
             not_said("y", "which of angle, energy") + not_said("x", "whether energy")),
        ):
            with self.subTest(shape=shape, lists=lists):
                self.assert_axes(self.read(shape, lists), *expected, said=said)

    def test_the_dimensions_that_a_file_does_not_name(self) -> None:
        lists = {"energy": 3, "y": 6, "x": 9}
        for attrs in ({"axes": ["energy"]}, {"axes": ["energy", "x"]}, {"energy_indices": 0}, {}):
            with self.subTest(attrs=attrs):
                self.assert_axes(self.read((3, 6, 9), lists, **attrs), "energy", "y", "x")
        # Named without a place, and two dimensions have the length of x.
        stack = self.read((3, 9, 9), lists | {"y": 9}, axes=["energy", "x"])
        self.assert_axes(stack, "energy", "", "", said=not_said("y, x", "which of x, y"))
        # A "." says that there is none.
        self.assert_axes(self.read((3, 6, 9), lists, axes=["energy", ".", "."]), "energy", "", "")

    def test_several_lists_for_one_dimension(self) -> None:
        lists = {"beam_current": [300.0, 299.0, 299.5, 298.0], "count_time": [0.5] * 4, "energy": 4, "y": 6, "x": 9}
        places = {f"{name}_indices": 0 for name in ("beam_current", "count_time", "energy")}
        stack = self.read((4, 6, 9), lists, **places, y_indices=1, x_indices=2)
        self.assert_axes(stack, "energy", "y", "x", said=not_said("z", "which of beam_current, energy", "is energy"))
        curve = self.read((6,), {"delay": 6, "chi": 6}, delay_indices=0, chi_indices=0)
        self.assert_axes(curve, "", said=not_said("x", "which of chi, delay"))

    def test_lists_written_as_columns_count_like_the_others(self) -> None:
        """(n, 1), as some programs write them: the time stamps are not alone beside th."""

        def column(*values: float) -> np.ndarray:
            return np.array(values).reshape(-1, 1)

        th, stamps = column(-2.0, -1.0, 0.0, 1.0, 2.0), column(*(np.arange(5.0) + 1.7e9))
        browse = "; 2 other array(s) in the file: Browse… shows them"
        for lists, attrs, axis, which in (
            ({"th": th, "time": stamps}, {}, "", "which of th, time"),
            ({"th": (th, 1), "time": stamps}, {}, "th", ""),
            ({"th": th, "time": stamps}, {"th_indices": 0, "time_indices": 0}, "", "which of th, time"),
            ({"energy": th + 700, "i0": column(3.0, 1.0, 2.0, 5.0, 4.0)}, {}, "energy", "which of energy, i0"),
        ):
            with self.subTest(lists=lists, attrs=attrs):
                said = which and not_said("x", which, f"is {axis}" if axis else "numbered")
                self.assert_axes(self.read((5,), lists, **attrs), axis, said=said + browse)

    def test_lists_that_are_linked_have_the_names_of_the_links(self) -> None:
        for outside in (False, True):
            with self.subTest(outside=outside):
                h5, data = self.data_group(signal="counts")
                nx.field(data, "counts", np.ones((6, 9, 12)))
                for name, size in (("energy", 6), ("sample_y", 9), ("sample_x", 12)):
                    values = np.arange(float(size)) + 10
                    if outside:
                        with h5py.File(self.folder / f"{name}.h5", "w") as other:
                            nx.field(other, "entry/value", values)
                        data[name] = h5py.ExternalLink(f"{name}.h5", "/entry/value")
                    else:
                        nx.field(h5, f"entry/motors/{name[::-1]}/value", values)
                        data[name] = h5py.SoftLink(f"/entry/motors/{name[::-1]}/value")
                h5.close()
                self.assert_axes(self.loaded()[0], "energy", "sample_y", "sample_x")

    def test_beside_a_link_that_leads_nowhere_no_list_is_the_only_one(self) -> None:
        for energies in (h5py.SoftLink("/entry/instrument/mono/energy"), h5py.ExternalLink("mono.h5", "/energy")):
            with self.subTest(energies=energies):
                h5, data = self.data_group(signal="counts")
                nx.field(data, "counts", np.arange(5.0))
                nx.field(data, "time", np.arange(5.0) + 10)
                data["energy"] = energies
                h5.close()
                [curve] = self.loaded()
                self.assertEqual((curve.x.values[0], curve.x.attrs["long_name"]), (0.0, "point"))
                self.assertIn(not_said("x", "whether time"), import_remarks([curve]))

    def test_energies_that_were_never_written(self) -> None:
        h5, data = self.data_group(signal="counts")
        nx.field(data, "counts", np.arange(5.0))
        nx.field(data, "time", np.arange(5.0) + 10)
        data.create_dataset("energy", (5,), "f8", chunks=(1,))
        h5.close()
        self.assert_axes(self.loaded()[0], "", said="; x axis numbered: /entry/data/energy was never written")

    def test_energies_of_their_own_for_each_layer(self) -> None:
        stack = self.read((3, 7, 9), {"energies": np.ones((3, 9))})
        self.assertIn(not_said("z, x", "whether energies"), import_remarks([stack]))

    def test_offsets_and_scaling_factors(self) -> None:
        h5, data = self.data_group(signal="counts", axes="energy")
        nx.field(data, "counts", np.array([1, 2, 3], np.int16))
        nx.field(data, "counts_offset", 1.0)
        nx.field(data, "counts_scaling_factor", 10.0)
        nx.field(data, "energy", [0.0, 1.0, 2.0], "eV")
        nx.field(data, "energy_offset", 1400.0)
        nx.field(data, "energy_scaling_factor", 0.5)
        h5.close()
        [spectrum] = self.loaded()
        np.testing.assert_array_equal(spectrum.values, [20.0, 30.0, 40.0])
        np.testing.assert_array_equal(spectrum.x.values, [700.0, 700.5, 701.0])

    def test_units_and_labels(self) -> None:
        for units, long_name, label in (
            ("electron_volt", "Photon energy (eV)", "Photon energy [eV]"),
            ("um", "Position [µm]", "Position [µm]"),
            ("micrometers", "", "axis [µm]"),
            ("Electronvolts", "", "axis [eV]"),
            ("1/Angstrom", "", "axis [1/Å]"),
            ("s", "", "axis [s]"),
            ("K", "", "axis [K]"),
            ("", "Step", "Step []"),
        ):
            with self.subTest(units=units):
                h5, data = self.data_group(signal="counts", axes="axis")
                nx.field(data, "counts", np.arange(3.0))
                nx.field(data, "axis", np.arange(3.0), units, **({"long_name": long_name} if long_name else {}))
                h5.close()
                self.assertEqual(self.labels(self.loaded()[0]), [label])

    def test_shapes(self) -> None:
        for shape, interpretation, expected in (
            ((1, 1, 5), "", (5,)),
            ((1, 4, 5), "", (1, 4, 5)),
            ((2, 3, 4, 5), "", (2, 3, 4, 5)),
            ((1, 2, 3, 4, 5), "", (2, 3, 4, 5)),
            ((4, 5, 3), "rgb-image", (1, 4, 5)),
            ((2, 4, 5, 3), "rgba-image", (2, 4, 5)),
        ):
            with self.subTest(shape=shape):
                h5, data = self.data_group(signal="counts")
                nx.field(data, "counts", np.ones(shape), interpretation=interpretation)
                h5.close()
                [one] = self.loaded()
                self.assertEqual(one.full_data.shape if hasattr(one, "full_data") else one.data.shape, expected)

    def test_a_spectrum_of_one_energy_along_another_axis(self) -> None:
        h5, data = self.data_group(signal="counts", axes=["photon_energy", "field"])
        nx.field(data, "counts", np.arange(5.0).reshape(1, 5))
        nx.field(data, "photon_energy", [707.0], "eV", long_name="Photon energy")
        nx.field(data, "field", np.arange(5.0), "mT")
        h5.close()
        [curve] = self.loaded()
        self.assertEqual(self.labels(curve), ["field [mT]"])
        self.assertEqual(photon_energy_from_metadata(curve.attrs), 707.0)

    def cut(self, **axes: int) -> ImageStack:
        """An array over ``axes`` (their sizes), brightest at index 1 of the
        long ones, each axis counting from 100."""
        h5, data = self.data_group(signal="counts", axes=list(axes))
        values = np.zeros(list(axes.values()))
        values[tuple(min(1, size - 1) for size in values.shape)] = 7.0
        nx.field(data, "counts", values)
        for name, size in axes.items():
            long_name = {"hv": "Photon energy", "energy": "Kinetic energy"}.get(name, name)
            units = "eV" if name != long_name else "deg"
            nx.field(data, name, np.arange(float(size)) + 100, units, long_name=long_name)
        h5.close()
        [stack] = self.loaded()
        return stack

    def test_one_image_over_energies_stays_one(self) -> None:
        for axes in ({"scan": 1, "angle": 3, "energy": 4}, {"angle": 3, "scan": 1, "energy": 4}):
            with self.subTest(axes=axes):
                stack = self.cut(**axes)
                self.assertEqual(self.labels(stack), ["scan [deg]", "angle [deg]", "Kinetic energy [eV]"])
                self.assertEqual((stack.data.shape, stack.data[0, 1, 1]), ((1, 3, 4), 7.0))

    def test_a_stack_at_one_photon_energy(self) -> None:
        stack = self.cut(hv=1, tilt=2, angle=3, energy=4)
        self.assertEqual(self.labels(stack), ["Kinetic energy [eV]", "tilt [deg]", "angle [deg]"])
        self.assertEqual((stack.data.shape, stack.data[1, 1, 1]), ((4, 2, 3), 7.0))
        self.assertEqual(photon_energy_from_metadata(stack.data_array.attrs), 100.0)

    def test_images_at_one_photon_energy_joined_keep_it(self) -> None:
        def files(*energies: float) -> list[Path]:
            paths = [self.folder / f"image_{index}.nxs" for index in range(len(energies))]
            for path, energy in zip(paths, energies):
                with nx.writing(path) as h5:
                    names = ["energy", "y", "x"]
                    data = nx.group(nx.entry(h5), "data", "NXdata", signal="data", axes=names)
                    nx.field(data, "data", np.ones((1, 4, 5)))
                    for name, values, unit in zip(names, ([energy], np.arange(4.0), np.arange(5.0)), ("eV", "um", "um")):
                        nx.field(data, name, values, unit)
            return paths

        pair = load_stacks_from_files(files(700.0, 700.0))
        self.assertEqual(self.labels(pair)[0], "layer [index]")
        recorded = pair.data_array.attrs["user_metadata"]["energy"]
        self.assertEqual((recorded["value"], recorded["units"]), (700.0, "eV"))
        experiment = Experiment()
        images = [experiment.add_stack(load_stack_auto(path)) for path in files(700.0, 700.0)]
        made = experiment.stack_items([image.item_id for image in images]).stack
        self.assertEqual(made.data_array.attrs["user_metadata"]["energy"]["value"], 700.0)
        scan = load_stacks_from_files(files(700.0, 702.0))
        self.assertEqual((self.labels(scan)[0], scan.z_coords.tolist()), ("energy [eV]", [700.0, 702.0]))

    def test_the_measured_energy_of_an_image_comes_before_its_axis(self) -> None:
        def files(name: str, long_name: str = "") -> list[Path]:
            paths = [self.folder / f"{name}_{number}.nxs" for number in range(2)]
            for number, path in enumerate(paths):
                with nx.writing(path) as h5:
                    entry = nx.entry(h5)
                    nx.field(nx.group(entry, "monochromator", "NXmonochromator"), "energy", 700.35 + 2 * number, "eV")
                    nx.field(entry, "calibrated", 701.5, "eV")
                    data = nx.group(entry, "data", "NXdata", signal="data", axes=[name, "y", "x"])
                    nx.field(data, "data", np.ones((1, 4, 5)))
                    nx.field(data, name, [700.0 + 2 * number], "eV")
                    if long_name:
                        data[name].attrs["long_name"] = long_name
            return paths

        profile = {"metadata": [{"path": "/entry/calibrated", "label": "Photon Energy"}]}
        for name, long_name in (("photon_energy", ""), ("hv", ""), ("energy", "Photon energy")):
            with self.subTest(name):
                paths = files(name, long_name)
                attrs = load_stack_auto(paths[0]).data_array.attrs
                self.assertEqual(attrs["user_metadata"][long_name or name]["value"], 700.0)
                self.assertEqual(photon_energy_from_metadata(attrs), 700.35)
                joined = load_stacks_from_files(paths).data_array.attrs
                self.assertEqual([photon_energy_from_metadata(joined, (at, 2)) for at in range(2)], [700.35, 702.35])
                named = load_stack_from_h5(paths[0], import_profile=profile).data_array.attrs
                self.assertEqual(photon_energy_from_metadata(named), 701.5)

    def test_what_has_no_dataset_is_said(self) -> None:
        h5, data = self.data_group(signal="counts", axes=["x", "y"], x_indices=0, y_indices=0)
        for name in ("counts", "x", "y"):
            nx.field(data, name, np.arange(5.0))
        nx.field(nx.group(h5["entry"], "large", "NXdata", signal="data"), "data", np.ones((2,) * 6))
        nx.field(nx.group(h5["entry"], "good", "NXdata", signal="data"), "data", np.arange(5.0))
        h5.close()
        unread: list[str] = []
        self.assertEqual([one.name for one in load_all_from_h5(self.path, unread=unread)], ["scan"])
        self.assertEqual(unread, [
            "scan.nxs:/entry/data/counts (single points of a map)",
            "scan.nxs:/entry/large/data (it has 6 dimensions)",
        ])

    def test_a_scan_that_was_stopped(self) -> None:
        h5, data = self.data_group(signal="counts", axes="energy")
        nx.field(data, "counts", np.arange(5.0))
        nx.field(data, "energy", [1.0, 2.0, 3.0, np.nan, np.nan], "eV")
        images = nx.group(h5["entry"], "images", "NXdata", signal="data", axes=["energy", ".", "."])
        images.create_dataset("data", (5, 40, 50), "f4", chunks=(1, 40, 50))[:3] = 1.0
        nx.field(images, "energy", np.arange(5.0), "eV")
        h5.close()
        curve, stack = self.loaded()
        self.assertEqual(curve.x.values.tolist(), [1.0, 2.0, 3.0])
        self.assertIn("3 of 5 points", curve.attrs[IMPORT_NOTE_KEY])
        self.assertEqual(stack.z_coords.tolist(), [0.0, 1.0, 2.0])

    def test_a_stack_at_one_photon_energy_that_was_never_written(self) -> None:
        names = ["hv", "energy", "y", "x"]
        h5, data = self.data_group(signal="counts", axes=names)
        data.create_dataset("counts", (1, 5, 6, 7), "f8", chunks=(1, 1, 6, 7))
        for name, size in zip(names, (1, 5, 6, 7)):
            nx.field(data, name, np.arange(float(size)) + 100, "eV" if name in ("hv", "energy") else "um")
        h5.close()
        [stack] = self.loaded()
        self.assertEqual(stack.data.shape, (0, 6, 7))
        self.assertIn("0 of 5 images are in the file", import_remarks([stack]))

    def test_points_of_a_spectrum_that_were_never_written(self) -> None:
        """A scan that still runs: HDF5 gives zeros for what is not in the file."""
        def fill(counts: slice, energies: slice) -> None:
            with nx.writing(self.path) as h5:
                data = nx.group(nx.entry(h5), "data", "NXdata", signal="counts", axes=["energy"])
                for name, first, written in (("counts", 100.0, counts), ("energy", 700.0, energies)):
                    values = data.create_dataset(name, (8,), "f8", chunks=(1,))
                    values[written] = (first + np.arange(8.0))[written]
                data["energy"].attrs["units"] = "eV"

        for energies in (slice(5), slice(8)):
            fill(slice(5), energies)
            [curve] = self.loaded()
            self.assertEqual(curve.values.tolist(), [100.0, 101.0, 102.0, 103.0, 104.0])
            self.assertEqual(curve.x.values.tolist(), [700.0, 701.0, 702.0, 703.0, 704.0])
            self.assertEqual(
                import_remarks([curve]), "; scan.nxs: 5 of 8 points are in the file (the others were never written)"
            )
        fill(slice(2, 5), slice(8))  # each point keeps its energy
        [curve] = self.loaded()
        self.assertEqual((curve.x.values.tolist(), curve.values.tolist()), ([702.0, 703.0, 704.0], [102.0, 103.0, 104.0]))
        fill(slice(0), slice(8))
        with self.assertRaisesRegex(ValueError, "never written"):
            self.loaded()
        # Counted, and the energies are written later: no point is at 0 eV.
        fill(slice(5), slice(3))
        [curve] = self.loaded()
        self.assertEqual(curve.x.values.tolist(), [700.0, 701.0, 702.0])
        self.assertIn("3 of 5 points have a place on the axis", import_remarks([curve]))
        fill(slice(5), slice(0))
        [curve] = self.loaded()
        self.assertEqual((self.labels(curve), curve.size), (["point [index]"], 5))
        self.assertIn("/entry/data/energy was never written", import_remarks([curve]))

    def test_a_factor_without_a_value_is_not_zero(self) -> None:
        # Made before the scan and never written, it gave 0, and with it a spectrum of zeros.
        def fill(field: str, what: str, state: str) -> None:
            h5, data = self.data_group(signal="counts", axes=["energy"])
            nx.field(data, "counts", np.arange(5.0) + 100, "A")
            nx.field(data, "energy", np.arange(5.0) + 700, "eV")
            if state == "a file gone":
                data[f"{field}_{what}"] = h5py.ExternalLink("gone.h5", "/factor")
            else:
                made = data.create_dataset(f"{field}_{what}", (), "f8")
                if state != "never written":
                    made[()] = float(state)
            h5.close()

        for state, said in (("never written", "was never written"), ("a file gone", "is not there")):
            for what in ("scaling_factor", "offset"):
                with self.subTest(state=state, what=what):
                    fill("counts", what, state)
                    [curve] = self.loaded()
                    self.assertEqual(curve.values.tolist(), [100.0, 101.0, 102.0, 103.0, 104.0])
                    self.assertEqual(curve.attrs.get("units", ""), "")
                    self.assertIn(f"the values are not scaled: counts_{what} {said}", import_remarks([curve]))
                    fill("energy", what, state)
                    [curve] = self.loaded()
                    self.assertEqual((self.labels(curve), curve.size), (["point [index]"], 5))
                    self.assertIn(f"/entry/data/energy: energy_{what} {said}", import_remarks([curve]))
        fill("counts", "scaling_factor", "0")  # written, it is what the file says
        [curve] = self.loaded()
        self.assertEqual((curve.values.tolist(), curve.attrs["units"]), ([0.0] * 5, "A"))

    def test_errors_shorter_than_their_signal_keep_its_energies(self) -> None:
        # Of a scan that was stopped between the two: six energies for five errors
        # were taken for the edges of bins, and every error was half a step off.
        energy = np.arange(6.0) + 700
        for counts, errors, edges in ((6, 5, 0), (5, 6, 0), (6, 4, 0), (6, 6, 0), (5, 5, 0), (6, 5, 1)):
            with self.subTest(counts=counts, errors=errors, edges=edges):
                longer = max(counts, errors)
                h5, data = self.data_group(signal="counts", axes=["energy"])
                nx.field(data, "counts", 100 + np.arange(float(counts)))
                nx.field(data, "counts_errors", 1 + np.arange(float(errors)))
                # (5 and 5 with six energies, and with one more than the longer: the edges.)
                whole = np.arange(longer + 1.0) + 699.5 if edges else energy
                nx.field(data, "energy", whole, "eV")
                h5.close()
                main, beside = self.loaded()
                first = 700.5 if (counts, errors) == (5, 5) else 700.0
                self.assertEqual(main.x.values.tolist(), [first + point for point in range(counts)])
                self.assertEqual(beside.x.values.tolist(), [first + point for point in range(errors)])
                said = f"counts has {counts} values and counts_errors {errors}, both are taken from the first on"
                self.assertEqual(said in import_remarks([main, beside]), counts != errors)
        # One error for all the points is not behind them.
        for count in (5, 6):  # points, and the edges of bins
            h5, data = self.data_group(signal="counts", axes=["energy"])
            nx.field(data, "counts", 100 + np.arange(5.0))
            nx.field(data, "counts_errors", [1.0])
            nx.field(data, "energy", 700 + np.arange(float(count)), "eV")
            h5.close()
            [curve] = self.loaded()
            self.assertEqual(curve.x[0], 700.0 if count == 5 else 700.5)
            self.assertEqual(import_remarks([curve]), "")

    def test_one_array_over_two_axes_is_two_spectra(self) -> None:
        # Only the first was read; the others were "the same counts".
        for how in ("binding", "scaled", "the same"):
            with self.subTest(how=how):
                h5, data = self.data_group(signal="counts", axes=["energy"])
                nx.field(data, "counts", np.arange(5.0) + 100)
                nx.field(data, "energy", np.arange(5.0) + 900, "eV")
                second = nx.group(h5["entry"], "second", "NXdata", signal="counts", axes=["energy"])
                second["counts"] = h5py.SoftLink("/entry/data/counts")
                nx.field(second, "energy", 586.6 - np.arange(5.0) if how == "binding" else np.arange(5.0) + 900, "eV")
                if how == "scaled":
                    second["counts_scaling_factor"] = 2.0
                h5.close()
                curves = self.loaded()
                found = [(float(curve.x[0]), float(curve.values[0])) for curve in curves]
                other = {"binding": [(586.6, 100.0)], "scaled": [(900.0, 200.0)], "the same": []}[how]
                self.assertEqual(found, [(900.0, 100.0), *other])

    def test_the_unit_of_images_comes_along(self) -> None:
        # Without it the mean of 0 and 2π rad was 3.14, not 0.
        for value, unit, expected in (([0.0, 2 * np.pi], "rad", 0.0), ([0.0, 360.0], "deg", 0.0), ([1.0, 3.0], "V", 2.0)):
            with self.subTest(unit=unit):
                h5, data = self.data_group(signal="phase")
                nx.field(data, "phase", np.ones((2, 4, 5)) * np.reshape(value, (2, 1, 1)), unit)
                h5.close()
                [stack] = self.loaded()
                self.assertEqual(stack.data_array.attrs["units"], unit)
                mean = average_layers(stack).data[0]
                turn = {"rad": 2 * np.pi, "deg": 360.0}.get(unit, np.inf)
                away = np.abs(mean - expected)
                np.testing.assert_allclose(np.minimum(away, np.abs(turn - away)), 0, atol=1e-5)

    def test_an_energy_that_was_never_written_is_not_zero(self) -> None:
        h5, data = self.data_group(signal="counts")
        nx.field(data, "counts", np.ones((3, 4, 5)))
        mono = nx.group(nx.group(h5["entry"], "instrument", "NXinstrument"), "mono", "NXmonochromator")
        mono.create_dataset("energy", (), "f8").attrs["units"] = "eV"
        h5.close()
        attrs = self.loaded()[0].data_array.attrs
        self.assertIsNone(photon_energy_from_metadata(attrs, (0, 3)))
        self.assertNotIn("/entry/instrument/mono/energy", attrs["h5_scalar_and_string_items"])

    def scan(self, *files: tuple[list[float], str], second: bool = False) -> list[Path]:
        """Files with a stack each, over these energies; ``second``: and with an image of a second detector."""
        paths = [self.folder / f"scan_{number}.nxs" for number in range(len(files))]
        for path, (energies, unit) in zip(paths, files):
            with nx.writing(path) as h5:
                one = nx.entry(h5)
                data = nx.group(one, "data", "NXdata", signal="data", axes=["energy", "y", "x"])
                nx.field(data, "data", np.ones((len(energies), 4, 5)))
                nx.field(data, "energy", energies, unit)
                groups = [data]
                if second:
                    groups.append(nx.group(one, "other", "NXdata", signal="data", axes=["y", "x"]))
                    nx.field(groups[1], "data", np.zeros((4, 5)))
                for place in groups:
                    nx.field(place, "y", np.arange(4.0), "um")
                    nx.field(place, "x", np.arange(5.0), "um")
        return paths

    def test_files_in_ev_and_in_kev_are_one_scan(self) -> None:
        stack = load_stacks_from_files(self.scan(([700.0, 701.0], "eV"), ([0.702, 0.703], "keV")))
        self.assertEqual(self.labels(stack)[0], "energy [eV]")
        np.testing.assert_allclose(stack.z_coords, [700, 701, 702, 703], rtol=1e-12)
        stack = load_stacks_from_files(self.scan(([0.7, 0.701], "keV"), ([702.0, 703.0], "eV")))
        self.assertEqual(self.labels(stack)[0], "energy [keV]")
        np.testing.assert_allclose(stack.z_coords, [0.7, 0.701, 0.702, 0.703], rtol=1e-12)
        # Of two quantities the numbers are no axis.
        stack = load_stacks_from_files(self.scan(([700.0, 701.0], "eV"), ([702.0, 703.0], "mm")))
        self.assertEqual(self.labels(stack)[0], "layer [index]")

    def test_the_images_that_a_stack_of_files_leaves_out_are_counted(self) -> None:
        """One stack takes one image, or stack, of each file."""
        files = ([700.0, 701.0], "eV"), ([702.0, 703.0], "eV")
        self.assertEqual(import_remarks([load_stacks_from_files(self.scan(*files))]), "")
        stack = load_stacks_from_files(self.scan(*files, second=True))
        said = "; 2 more image dataset(s) of these files left out: Load opens them"
        self.assertEqual((stack.n_images, import_remarks([stack])), (4, said))
        # Load brings both, and an exported file has no more than its images.
        path = self.folder / "scan_0.nxs"
        self.assertEqual(import_remarks(load_all_from_h5(path, everything=False)), "")
        one = load_stack_auto(path)
        self.assertIn("1 more image dataset(s)", import_remarks([one]))
        export_image_item_tiff(Experiment().add_stack(one), self.folder / "export.tif")
        self.assertEqual(import_remarks([load_stack_auto(self.folder / "export.tif")]), "")
        # The console names them, and how it reads them: once.
        self.assertEqual(
            load(str(path))[2], '; read /entry/data/data, it also holds /entry/other/data (Load(file, "…") reads those)'
        )
        # Nor has the exported stack of the files, which says so of each file.
        self.assertEqual(stack.data_array.attrs["source_metadata"][1]["nexus_more_images"], 1)
        export_image_item_tiff(Experiment().add_stack(stack), self.folder / "joined.tif")
        again = load_stack_auto(self.folder / "joined.tif")
        self.assertEqual((again.n_images, import_remarks([again])), (4, ""))

    def test_color_images_of_several_files_are_one_stack(self) -> None:
        paths = [self.folder / f"colors_{number}.nxs" for number in range(2)]
        for number, path in enumerate(paths):
            with nx.writing(path) as h5:
                data = nx.group(nx.entry(h5), "data", "NXdata", signal="data")
                nx.field(data, "data", np.full((3, 8, 9, 3), 10.0 + number), interpretation="rgb-image")
        stack = load_stacks_from_files(paths)
        self.assertEqual(stack.data.shape, (6, 8, 9))
        np.testing.assert_allclose(stack.data[:, 0, 0], [10, 10, 10, 11, 11, 11])
        with nx.writing(paths[0]) as h5:
            nx.field(nx.group(nx.entry(h5), "data", "NXdata", signal="data"), "data", np.ones((3, 4, 8, 9)))
        with self.assertRaisesRegex(ValueError, "holds 4D data"):
            load_stacks_from_files(paths)

    def test_broken_files(self) -> None:
        h5, data = self.data_group(signal="nothing", axes=["gone"], default="nowhere")
        h5.attrs["default"] = "entry"
        h5["entry"].attrs["default"] = "missing"
        nx.field(data, "data", np.arange(5.0))
        data["circle"] = h5py.SoftLink("/entry/data/circle")
        data["lost"] = h5py.SoftLink("/entry/nowhere")
        data.attrs["empty"] = h5py.Empty("f4")
        h5["entry/up"] = h5py.SoftLink("/")
        h5["entry/round"] = h5["entry"]
        h5.close()
        [curve] = self.loaded()
        self.assertEqual(self.labels(curve), ["point [index]"])
        self.assertIn("/entry/data/gone not found", import_remarks([curve]))
        self.assertEqual(len(load_browsable_experiment(self.path).items()), 1)

    def test_an_empty_scan(self) -> None:
        h5, data = self.data_group(signal="data")
        nx.field(data, "data", np.zeros((0, 4, 5)))
        h5.close()
        with self.assertRaises(ValueError):
            load_browsable_experiment(self.path)


class LinkTests(NexusFileCase):
    def master(self, *, there: bool = True) -> None:
        if there:
            with h5py.File(self.folder / "raw.h5", "w") as h5:
                nx.field(h5, "frames", np.ones((3, 4, 5)))
                nx.field(h5, "mono", [700.0, 701.0, 703.0], "eV")
        h5, data = self.data_group(signal="data", axes=["energy", ".", "."])
        detector = nx.group(h5["entry"], "detector", "NXdetector")
        detector["data"] = h5py.ExternalLink("raw.h5", "/frames")
        data["data"] = h5py.SoftLink("/entry/detector/data")
        data["energy"] = h5py.ExternalLink("raw.h5", "/mono")
        h5.close()

    def test_links_are_followed_and_nothing_comes_twice(self) -> None:
        self.master()
        [stack] = load_all_from_h5(self.path)
        self.assertEqual(stack.data_array.attrs["h5_dataset_path"], "/entry/data/data")
        self.assertEqual(stack.z_coords.tolist(), [700.0, 701.0, 703.0])
        self.assertEqual(len(load_browsable_experiment(self.path).items()), 1)

    def test_a_file_that_is_not_there_is_named(self) -> None:
        self.master(there=False)
        for read in (self.loaded, lambda: load_browsable_experiment(self.path), lambda: load_stack_auto(self.path)):
            with self.assertRaisesRegex(ValueError, "raw.h5, to which it links, is not there"):
                read()

    def test_a_file_that_is_online_only_is_not_opened(self) -> None:
        self.master()
        raw = self.folder / "raw.h5"
        CloudDrive(self, raw)
        opened = []
        real = h5py.Group.__getitem__

        def noted(group, name):
            found = real(group, name)
            opened.append(Path(found.file.filename).name if hasattr(found, "file") else "")
            return found

        with patch.object(h5py.Group, "__getitem__", noted):
            for read in (self.loaded, lambda: load_browsable_experiment(self.path), lambda: load_stack_auto(self.path)):
                with self.assertRaisesRegex(ValueError, "raw.h5 .online only: download it first."):
                    read()
        self.assertNotIn("raw.h5", opened)

    def test_a_link_by_way_of_another_file_to_one_that_is_online_only(self) -> None:
        raw = self.folder / "raw.h5"
        with h5py.File(raw, "w") as h5:
            h5["frames"] = np.ones((3, 4, 5))
        with h5py.File(self.folder / "between.h5", "w") as h5:
            h5["further"] = h5py.ExternalLink("raw.h5", "/frames")
            h5["round"] = h5py.ExternalLink("between.h5", "/round")
        layout = h5py.VirtualLayout((3, 4, 5), "f8")
        layout[:] = h5py.VirtualSource("between.h5", "further", (3, 4, 5))
        with h5py.File(self.path, "w") as h5:
            h5["images"] = h5py.ExternalLink("between.h5", "/further")
            h5["round"] = h5py.ExternalLink("between.h5", "/round")
        with h5py.File(self.folder / "virtual.h5", "w") as h5:
            h5.create_virtual_dataset("images", layout)
        self.assertEqual(load_stack_auto(self.path).data.shape, (3, 4, 5))
        CloudDrive(self, raw)
        with h5py.File(self.path, "r") as h5:
            missing: list[str] = []
            self.assertIsNone(h5_get(h5, "images", missing))
            self.assertEqual(missing, ["raw.h5 (online only: download it first)"])
        with self.assertRaisesRegex(ValueError, "raw.h5 .online only: download it first."):
            load_stack_auto(self.path)
        with self.assertRaisesRegex(ValueError, "in raw.h5, which is online only"):
            load_stack_auto(self.folder / "virtual.h5")

    def test_the_photon_energy_beside_a_stxm_image(self) -> None:
        # The files of a real microscope have it there and nowhere else.
        image, line, stack = (["sample_y", "sample_x"], (4, 5)), (["energy", "sample_x"], (3, 5)), (None, (4, 5, 4))
        for said, (axes, shape), definition, energy, more, known in (
            ("one", image, "NXstxm", [350.0], {}, 350.0),
            ("with a factor", image, "NXstxm", [35.0], {"energy_scaling_factor": 10.0}, 350.0),
            ("with an offset", image, "NXstxm", [50.0], {"energy_offset": 300.0}, 350.0),
            ("never written", image, "NXstxm", None, {}, None),
            ("no definition", image, "", [350.0], {}, None),
            ("an axis", line, "NXstxm", [349.0, 350.0, 351.0], {}, None),
            ("an axis that is not placed", stack, "NXstxm", [349.0, 350.0, 351.0, 352.0], {}, None),
        ):
            with self.subTest(said):
                h5, data = self.data_group(signal="data", **({"axes": axes} if axes else {}))
                if definition:
                    h5["entry/definition"] = definition
                nx.field(data, "data", np.ones(shape))
                nx.field(data, "sample_x", np.arange(5.0), units="um")
                nx.field(data, "sample_y", np.arange(4.0), units="um")
                if energy is None:
                    data.create_dataset("energy", (1,), "f8").attrs["units"] = "eV"
                else:
                    nx.field(data, "energy", energy, units="eV")
                for name, value in more.items():
                    data[name] = value
                h5.close()
                attrs = self.loaded()[0].data_array.attrs
                layers = shape[0] if len(shape) == 3 else 1
                self.assertEqual({photon_energy_from_metadata(attrs, (layer, layers)) for layer in range(layers)}, {known})

    def test_the_monochromator_goes_before_the_energy_beside_the_image(self) -> None:
        h5, data = self.data_group(signal="data", axes=["y", "x"])
        h5["entry/definition"] = "NXstxm"
        nx.field(data, "data", np.ones((4, 5)))
        nx.field(data, "energy", [360.0], units="eV")
        nx.field(nx.group(h5["entry"], "mono", "NXmonochromator"), "energy", 400.0, units="eV")
        h5.close()
        self.assertEqual(photon_energy_from_metadata(self.loaded()[0].data_array.attrs), 400.0)

    def test_text_of_an_older_program(self) -> None:
        h5, data = self.data_group(signal="data", axes=["x"])
        nx.field(data, "data", np.arange(5.0))
        nx.field(data, "x", np.arange(5.0) + 1)
        old = "\u00b5m".encode("latin-1")
        data["x"].attrs["units"] = np.bytes_(old)
        data["data"].attrs.create("units", old, dtype=h5py.string_dtype())  # of any length
        h5.close()
        (curve,) = self.loaded()
        self.assertEqual((curve.coords["x"].attrs["units"], curve.attrs["units"]), ("\u00b5m", "\u00b5m"))
        # Cut at a fixed length, within its last sign: the others stay.
        self.assertEqual(h5_text("20 \u00b0C, 5 \u00b5".encode()[:-1]), "20 \u00b0C, 5 \u00c2")
        self.assertEqual(h5_text("\U0001f600 \ud800"), "\U0001f600 \ud800")

    @unittest.skipUnless(os.name == "posix", "a link to a file, as anyone can make it")
    def test_the_file_beside_the_link_is_read_whatever_lies_beside_the_true_one(self) -> None:
        layout = h5py.VirtualLayout((3, 4, 5), "f8")
        layout[:] = h5py.VirtualSource("raw.h5", "frames", (3, 4, 5))
        for number, name in enumerate(("true", "linked"), start=1):
            (self.folder / name).mkdir()
            with h5py.File(self.folder / name / "raw.h5", "w") as h5:
                h5["frames"] = np.full((3, 4, 5), float(number))
        with h5py.File(self.folder / "true" / "scan.h5", "w") as h5:
            h5.create_virtual_dataset("images", layout)
        os.symlink(self.folder / "true" / "scan.h5", self.folder / "linked" / "scan.h5")
        CloudDrive(self, self.folder / "true" / "raw.h5")
        self.assertEqual(load_stack_auto(self.folder / "linked" / "scan.h5").data.max(), 2.0)

    def test_images_put_together_from_files_that_are_online_only(self) -> None:
        with h5py.File(self.folder / "raw.h5", "w") as h5:
            h5["frames"] = np.ones((3, 4, 5))
        layout = h5py.VirtualLayout((3, 4, 5), "f8")
        layout[:] = h5py.VirtualSource("raw.h5", "frames", (3, 4, 5))
        with h5py.File(self.path, "w") as h5:
            h5.create_virtual_dataset("images", layout)
        self.assertEqual(load_stack_auto(self.path).data.max(), 1.0)
        CloudDrive(self, self.folder / "raw.h5")
        with self.assertRaisesRegex(ValueError, "in raw.h5, which is online only"):
            load_stack_auto(self.path)


    def test_spectra_put_together_from_another_file(self) -> None:
        raw = self.folder / "raw.h5"
        with h5py.File(raw, "w") as h5:
            h5["counts"], h5["mono"] = np.arange(5.0), np.arange(5.0) + 700
        h5, data = self.data_group(signal="counts", axes=["energy"])
        for name, source in (("counts", "counts"), ("energy", "mono")):
            layout = h5py.VirtualLayout((5,), "f8")
            layout[:] = h5py.VirtualSource("raw.h5", source, (5,))
            data.create_virtual_dataset(name, layout)
        here = nx.group(h5["entry"], "here", "NXdata", signal="counts", axes=["energy"])
        here["counts"], here["energy"] = np.ones(5), data["energy"]
        h5.close()
        self.assertEqual([one.x.values[0] for one in self.loaded()], [700.0, 700.0])

        def look(reason: str) -> None:  # not the zeros that HDF5 gives
            unread: list[str] = []
            [curve] = load_all_from_h5(self.path, unread=unread)
            self.assertRegex(unread[0], f"/entry/data/counts .*raw.h5.*{reason}")
            self.assertEqual(self.labels(curve), ["point [index]"])
            self.assertRegex(import_remarks([curve]), f"x axis numbered: /entry/here/energy: .*raw.h5.*{reason}")

        with patch("pyathina.cloud_files.is_online_only", lambda path: Path(path) == raw):
            look("online only")
        raw.unlink()
        look("not there")


class ManyDatasetsTests(NexusFileCase):
    def test_the_time_grows_with_the_number_and_no_faster(self) -> None:
        # The whole file was read again for each dataset: 400 took 20 s.
        # (Against a smaller file: how fast the machine is does not matter.)
        def seconds(number: int) -> float:
            path = self.folder / f"many_{number}.h5"
            nx.many(path, number)
            begun = time.process_time()
            browsed = load_browsable_experiment(path)
            taken = time.process_time() - begun
            self.assertEqual(len(browsed.items()), 2 * number)
            return taken

        few = min(seconds(100) for _ in range(3))
        self.assertLess(seconds(800), 24 * few)  # 8 times as many; it would be 64 times

    def test_the_file_is_looked_through_once(self) -> None:
        nx.many(self.path, 5)
        with patch("pyathina.nexus_reading.visit_h5_items", wraps=visit_h5_items) as visit:
            load_browsable_experiment(self.path)
            load_all_from_h5(self.path)
        self.assertEqual(visit.call_count, 2)


class OwnEntryTests(NexusFileCase):
    def test_what_was_loaded_is_kept_in_an_experiment(self) -> None:
        nx.nxxps(self.path)
        spectrum = self.loaded()[0]
        nx.nxmpes_arpes(self.path)
        [stack] = self.loaded()
        experiment = Experiment()
        experiment.add_profile(spectrum, name="Fe 2p", kind="HDF5 dataset")
        experiment.add_stack(stack, name="map")
        save_experiment_hdf5(experiment, self.folder / "experiment.h5")
        with h5py.File(self.folder / "experiment.h5") as h5:
            self.assertEqual(broken_rules(h5), [])
            self.assertNotIn("definition", h5["entry"])
        curve, images = load_experiment_hdf5(self.folder / "experiment.h5").items()
        self.assertEqual(curve.profile.attrs["user_metadata"], spectrum.attrs["user_metadata"])
        self.assertEqual(photon_energy_from_metadata(images.stack.data_array.attrs), 105.0)

    def test_the_nexus_part_of_an_experiment_is_not_read(self) -> None:
        # An import profile guessed from an experiment named the first dataset of
        # /entry, whose place is another one after the next save.
        experiment = Experiment()
        experiment.add_stack(ImageStack(np.zeros((1, 4, 4))), name="small")
        large = experiment.add_stack(ImageStack(np.zeros((3, 8, 8))), name="large")
        save_experiment_hdf5(experiment, self.path)
        guessed = guess_import_profile(self.path)
        self.assertEqual(guessed["data_path"], f"/datasets/{large.item_id}/current/data")

    def test_the_nexus_part_of_an_experiment_in_a_file_of_its_own(self) -> None:
        experiment = Experiment()
        fill(experiment)
        whole = self.folder / "experiment.h5"
        save_experiment_hdf5(experiment, whole)
        with h5py.File(whole) as source, h5py.File(self.path, "w") as h5:
            source.copy("entry", h5)
            h5.attrs["default"] = "entry"
        with h5py.File(self.path) as h5:
            contents = Contents(h5)
            back = {
                signal.path: load_h5_dataset(self.path, signal.path, contents=contents) for signal in contents.first
            }
            titles = {path: h5[path.rpartition("/")[0]]["title"][()].decode() for path in back}
        items = {item.name: item for item in experiment.items()}
        self.assertEqual(sorted(titles.values()), sorted(items))
        for path, data in back.items():
            item = items[titles[path]]
            known = item.profile if item.full_stack is None else item.full_stack.data_array
            array = getattr(data, "data_array", data)
            np.testing.assert_allclose(array.values, known.values, rtol=1e-6, err_msg=path)
            for dim, own in zip(array.dims, known.dims):
                np.testing.assert_allclose(array[dim].values, known[own].values, err_msg=path)
                self.assertEqual(array[dim].attrs["long_name"], known[own].attrs.get("long_name", own))


class ProgramTests(NexusFileCase, MainWindowTestCase):
    def test_an_xps_file_is_ready_for_peak_fitting(self) -> None:
        nx.nxxps(self.path)
        self.window.load_workspace_paths([str(self.path)])
        self.assertTrue(self._wait_until(lambda: len(self.window.experiment.items()) == 2))
        self.assertIn("Added 2 profile(s) separately; 3 other array(s)", self.window.statusBar().currentMessage())
        item = self.window.experiment.items()[0]
        self.assertEqual((item.name, item.kind), ("scan", "HDF5 dataset"))
        self.window.display_experiment_item(item.item_id)
        self.app.processEvents()
        before = set(self.window.peak_fit_windows)
        self.window.open_peak_fit()
        [fit] = set(self.window.peak_fit_windows) - before
        self.assertEqual((fit.axis_mode(), fit.photon_energy), ("binding", 1486.6))

    def test_the_whole_file(self) -> None:
        nx.nxxps(self.path)
        self.window._full_hdf5_import([self.path])
        self.assertTrue(self._wait_until(lambda: len(self.window.experiment.items()) == 5))
        self.assertIn("scan", [item.name for item in self.window.experiment.items()])
        self.assertEqual(source_data_paths(self.window.experiment), {self.path})

    def test_the_console(self) -> None:
        nx.nxxps(self.path)
        spectrum, _files, said = load(str(self.path))
        self.assertEqual(spectrum.name, "scan")
        self.assertIn("it also holds /fe2p/data/data_errors", said)
        raw, _files, said = load(str(self.path), "raw")
        self.assertEqual(raw.data.shape, (6, 20, 30))
        nx.nxmpes_arpes(self.path)
        self.assertEqual(load(str(self.path))[0].data.shape, (13, 5, 7))

    def write_scan(self, number: int, title: str = "", mode: str = "a") -> None:
        with h5py.File(self.path, mode) as h5:
            entry = nx.group(h5, f"{number}.1", "NXentry")
            if title:
                entry["title"] = title
            curve = nx.group(entry, "measurement", "NXdata", signal="counts", axes=["energy"])
            nx.field(curve, "counts", np.arange(9.0) * number)
            nx.field(curve, "energy", 700 + np.arange(9.0), "eV")
            image = nx.group(entry, "image", "NXdata", signal="data")
            nx.field(image, "data", np.full((4, 5), float(number)))
            nx.field(nx.group(entry, "detector", "NXdetector"), "raw", np.full((6, 7), 10.0 * number))

    def browsed_rows(self) -> list[dict]:
        """The rows of its Browse window, each as a drag names it."""
        self.window.browse_experiment_paths([self.path])
        self.assertTrue(self._wait_until(lambda: self.window.experiment_browser_windows))
        tree = self.window.experiment_browser_windows[-1].tree
        rows = tree.findItems("", Qt.MatchFlag.MatchContains | Qt.MatchFlag.MatchRecursive)
        nodes = [row.data(0, Qt.ItemDataRole.UserRole) for row in rows]
        return [node for node in nodes if node["type"] == "dataset"]

    def taken(self, rows: list[dict]) -> list[float]:
        """The largest value of each dataset that the rows bring."""
        before = {item.item_id for item in self.window.experiment.items()}
        payload = {"source_path": str(self.path), "nodes": rows}
        self.window.import_experiment_nodes(payload, self.window.experiment.root_folder_id)
        new = [item for item in self.window.experiment.items() if item.item_id not in before]
        for item in new:  # where it was read stays what the file calls it
            attrs = item.profile.attrs if item.full_stack is None else item.full_stack.data_array.attrs
            self.assertTrue(attrs["h5_dataset_path"].startswith("/"), attrs["h5_dataset_path"])
        return sorted(float(np.max(item.full_stack.data if item.profile is None else item.profile)) for item in new)

    def test_browsed_rows_bring_their_data_after_the_file_grew(self) -> None:
        self.write_scan(1, "Fe", "w")
        one_scan = self.browsed_rows()
        self.assertEqual(self.taken(one_scan), [1.0, 8.0, 10.0])
        self.write_scan(2, "Co")
        self.assertEqual(self.taken(one_scan), [1.0, 8.0, 10.0])
        two_scans = self.browsed_rows()
        self.write_scan(3, "Fe")  # a title again: the datasets get names without titles
        self.assertEqual(self.taken(one_scan), [1.0, 8.0, 10.0])
        self.assertEqual(self.taken(two_scans), [1.0, 2.0, 8.0, 10.0, 16.0, 20.0])
        self.assertIn("Imported 6 dataset(s) from scan.nxs.", self.window.statusBar().currentMessage())
        self.assertNotIn("changed", self.window.statusBar().currentMessage())

    def test_browsed_rows_that_are_gone_are_said(self) -> None:
        self.write_scan(1, mode="w")
        rows = self.browsed_rows()
        self.write_scan(2, mode="w")  # another file under this name, whose datasets have the same names
        self.assertEqual(self.taken(rows), [])
        self.assertIn("3 of the 3 selected are no longer in it", self.window.statusBar().currentMessage())

    def test_a_profile_that_is_active_wins(self) -> None:
        values = nx.nxmpes_arpes(self.path)
        profile = guess_import_profile(self.path)
        with patch.object(HDF5ImportProfileDialog, "active_profile", return_value=profile):
            self.window.load_workspace_paths([str(self.path)])
        [item] = self.window.experiment.items()
        self.assertEqual(item.stack.data.shape, values.shape)


if __name__ == "__main__":
    unittest.main()
