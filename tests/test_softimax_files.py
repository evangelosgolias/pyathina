"""SoftiMAX files: STXM_Control scans (.hdr/.xim) and raw ptychography scans
(NXstxm with Eiger frames), written here in the layout of the beamline's
own files (checked byte for byte against scans of 2026-10-24 and 2026-11-26)."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np

from pyathina.browser_items import IMPORTABLE_SUFFIXES
from pyathina.igor_io import load_browsable_experiment
from pyathina.io import (
    MATCHABLE_IMAGE_SUFFIXES,
    import_remarks,
    list_folder_stack_files,
    load_all_from_h5,
    load_dat_folder,
    load_stack_auto,
    load_stack_from_h5,
    load_stacks_from_files,
    with_files_read_along,
)
from pyathina.softimax_ptycho import is_softimax_ptycho_file
from pyathina.stxm_hdr import parse_stxm_header


def _points(values) -> str:
    return f"({len(values)}, " + ", ".join(f"{value:.4f}" for value in values) + ")"


def write_stxm_header(
    path: Path,
    *,
    x,
    y,
    energies,
    scan_type: str = "Image Scan",
    flags: str = "Image",
    images=(),
    regions: int = 1,
) -> None:
    """An STXM_Control header as SoftiMAX writes it: CRLF lines, a blank
    first line, tabs, counted lists."""
    region = [
        "{",
        f'\t\t\tPAxis = {{ Name = "Sample X"; Unit = "um"; Min = {x[0]}; Max = {x[-1]}; Dir = 1;',
        f"\t\t\t\tPoints = {_points(x)};",
        "};",
        "",
        f'\t\t\tQAxis = {{ Name = "Sample Y"; Unit = "um"; Min = {y[0]}; Max = {y[-1]}; Dir = 1;',
        f"\t\t\t\tPoints = {_points(y)};",
        "};",
        "}",
    ]
    lines = [
        "",
        f'ScanDefinition = {{ Label = "{path.name}"; Type = "{scan_type}"; '
        f'Flags = "{flags}"; Dwell = 10;',
        f"\tRegions = ({regions},",
        *(region[:-1] + ["},"]) * (regions - 1),
        *region[:-1],
        "});",
        "",
        f'\tStackAxis = {{ Name = "Energy"; Unit = "eV"; Min = {min(energies)}; '
        f"Max = {max(energies)}; Dir = 1;",
        f"\t\tPoints = {_points(energies)};",
        "};",
        "",
        "\tChannels = (1,",
        '{ Name = "PMT"; Unit = "Hz";});',
        "};",
        ' Time = "2026 October 24 10:44:52"; BeamFeedback = false; ShutterAutomatic = true;',
        "",
        'Energy = { Name = "Energy"; LastPosition = 842.00302; Status = 0; ControllerID = 303;};',
        " StorageRingCurrent = 395.9; EPUPhase = 0; Polarization = 0; Defocus = 50;",
        *(
            f"Image{index:03d}_0 = {{StorageRingCurrent = 395.90; Energy = {energy:.2f}; "
            f'Time = "2026 Oct 24 10:44:52"; ZP_dest= -10834.70; ZP_error = 0.01;}};'
            for index, energy in images
        ),
    ]
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode("latin-1"))


def write_xim(path: Path, counts: np.ndarray) -> None:
    """Counts as STXM_Control writes them: tab after every value, CRLF."""
    text = "".join(
        "".join(f"{int(value)}\t" for value in row) + "\r\n" for row in counts
    )
    path.write_bytes(text.encode("ascii"))


class StxmHeaderParserTests(unittest.TestCase):
    def test_parses_groups_lists_strings_numbers_and_booleans(self) -> None:
        text = (
            '\r\nA = { B = "two words"; N = 10; F = -1.5e-3; T = true;\r\n'
            "\tL = (3, 1, 2.5, -3);\r\n"
            "\tG = (2,\r\n{ X = 1;},\r\n{ X = 2;}); };\r\n"
            "ZP_dest= -10834.70; Empty = (0);\r\n"
        )
        self.assertEqual(
            parse_stxm_header(text),
            {
                "A": {
                    "B": "two words",
                    "N": 10,
                    "F": -0.0015,
                    "T": True,
                    "L": [1, 2.5, -3],
                    "G": [{"X": 1}, {"X": 2}],
                },
                "ZP_dest": -10834.70,
                "Empty": [],
            },
        )

    def test_unfinished_header_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            parse_stxm_header("A = { B = 1;")


class StxmScanTests(unittest.TestCase):
    x = [-5803.8368 + 0.15 * index for index in range(4)]
    y = [-603.4458 + 0.15 * index for index in range(3)]

    def test_image_scan_loads_counts_axes_and_energy(self) -> None:
        # Row r, column c holds 1000 + 10 r + c.
        counts = 1000 + 10 * np.arange(3)[:, None] + np.arange(4)[None, :]
        with TemporaryDirectory() as tmp:
            header = Path(tmp) / "Max_261024000.hdr"
            write_stxm_header(
                header, x=self.x, y=self.y, energies=[865.996], images=[(0, 866.0)]
            )
            write_xim(Path(tmp) / "Max_261024000_a.xim", counts)
            stack = load_stack_auto(header)
        self.assertEqual(stack.name, "Max_261024000")
        np.testing.assert_array_equal(stack.data, counts[None].astype(np.float32))
        # The row of an image is its QAxis point, in the file's order (on a
        # real focus scan, the sharpest row sat at the zone plate's focus
        # this way, and nine rows away the other).
        np.testing.assert_array_equal(stack.y_coords, [float(f"{v:.4f}") for v in self.y])
        np.testing.assert_array_equal(stack.x_coords, [float(f"{v:.4f}") for v in self.x])
        np.testing.assert_array_equal(stack.data_array.coords["z"].values, [865.996])
        self.assertEqual(
            [stack.axis_units(axis) for axis in ("x", "y", "z")], ["µm", "µm", "eV"]
        )
        self.assertEqual(stack.data_array.coords["x"].attrs["long_name"], "Sample X")
        attrs = stack.data_array.attrs
        self.assertEqual(attrs["stxm_scan_type"], "Image Scan")
        self.assertEqual(attrs["stxm_channel"], "PMT")
        self.assertEqual(attrs["stxm_dwell_ms"], 10)
        self.assertEqual(attrs["stxm_images_recorded"], 1)
        self.assertEqual(attrs["stxm_image_info"][0]["Energy"], 866.0)

    def _stopped_stack(self, folder: Path) -> Path:
        energies = [842.0, 842.583, 843.166, 843.749]
        header = folder / "Max_261024008.hdr"
        write_stxm_header(
            header,
            x=self.x,
            y=self.y,
            energies=energies,
            scan_type="NEXAFS Image Scan",
            flags="Image Stack",
            images=[(0, 841.99), (1, 842.59)],
        )
        for index in range(2):
            write_xim(
                folder / f"Max_261024008_a{index:03d}.xim",
                np.full((3, 4), 100 * (index + 1)),
            )
        return header

    def test_stopped_stack_loads_the_images_recorded_at_their_energies(self) -> None:
        with TemporaryDirectory() as tmp:
            stack = load_stack_auto(self._stopped_stack(Path(tmp)))
        self.assertEqual(stack.n_images, 2)
        np.testing.assert_array_equal(stack.data[:, 0, 0], [100.0, 200.0])
        np.testing.assert_array_equal(stack.data_array.coords["z"].values, [842.0, 842.583])
        attrs = stack.data_array.attrs
        self.assertEqual(attrs["stxm_scan_type"], "NEXAFS Image Scan")
        self.assertEqual(attrs["stxm_images_recorded"], 2)
        self.assertEqual(attrs["stxm_energies_planned"], 4)
        self.assertEqual(len(attrs["stxm_image_info"]), 2)

    def test_other_detector_channels_are_named(self) -> None:
        with TemporaryDirectory() as tmp:
            header = self._stopped_stack(Path(tmp))
            text = header.read_bytes().replace(b"Channels = (1,", b"Channels = (3,")
            text = text.replace(b'Unit = "Hz";});', b'Unit = "Hz";},{ Name = "Diode";},{ Name = "Spare";});')
            header.write_bytes(text)
            self.assertEqual(import_remarks([load_stack_auto(header)]), "")  # the images of one only
            write_xim(header.with_name(f"{header.stem}_b000.xim"), np.full((3, 4), 7))
            stack = load_stack_auto(header)
        np.testing.assert_array_equal(stack.data[:, 0, 0], [100.0, 200.0])
        self.assertEqual(
            import_remarks([stack]),
            f"; {header.name}: only PMT (_a) is loaded, not Diode (_b)",
        )

    def test_a_missing_image_does_not_hide_the_later_ones(self) -> None:
        # A cloud drive brings the files in any order: the images behind a
        # missing one were left out without a word.
        with TemporaryDirectory() as tmp:
            header = self._stopped_stack(Path(tmp))
            write_xim(Path(tmp) / "Max_261024008_a003.xim", np.full((3, 4), 400))
            stack = load_stack_auto(header)
        np.testing.assert_array_equal(stack.data[:, 0, 0], [100.0, 200.0, 400.0])
        np.testing.assert_array_equal(stack.z_coords, [842.0, 842.583, 843.749])
        self.assertEqual(
            import_remarks([stack]),
            "; Max_261024008.hdr: 3 of 4 images are loaded: Max_261024008_a002.xim is not there",
        )

    def test_the_newest_image_waits_until_it_is_whole(self) -> None:
        whole = b"5000\t5001\t5002\t5003\t\r\n" * 3
        for rest in (whole[:32], whole[:44], whole[:-5], b""):
            with self.subTest(rest=rest), TemporaryDirectory() as tmp:
                header = self._stopped_stack(Path(tmp))
                newest = Path(tmp) / "Max_261024008_a002.xim"
                newest.write_bytes(whole)
                self.assertEqual(load_stack_auto(header).n_images, 3)
                newest.write_bytes(rest)
                stack = load_stack_auto(header)
                np.testing.assert_array_equal(stack.data[:, 0, 0], [100.0, 200.0])
                self.assertEqual(
                    import_remarks([stack]),
                    "; Max_261024008.hdr: 2 of 4 images are loaded: "
                    "Max_261024008_a002.xim is not whole yet",
                )
                # Not the newest: an error, which names it.
                newest.write_bytes(whole)
                other = Path(tmp) / "Max_261024008_a001.xim"
                other.write_bytes(whole[:32])
                with self.assertRaisesRegex(ValueError, "^Max_261024008_a001.xim: its rows"):
                    load_stack_auto(header)
                other.write_bytes(whole[:-5])
                with self.assertRaisesRegex(ValueError, "^Max_261024008_a001.xim is cut off"):
                    load_stack_auto(header)

    def test_a_single_image_cut_off_in_its_last_number(self) -> None:
        with TemporaryDirectory() as tmp:
            header = Path(tmp) / "scan.hdr"
            write_stxm_header(header, x=self.x, y=self.y, energies=[700.0])
            image = Path(tmp) / "scan_a.xim"
            write_xim(image, np.full((3, 4), 1234))
            self.assertEqual(import_remarks([load_stack_auto(header)]), "")
            image.write_bytes(image.read_bytes()[:-5])  # 12, tab and line end gone
            stack = load_stack_auto(header)
            self.assertEqual(stack.data[0, -1, -1], 12)
            self.assertIn("its last line has no end", import_remarks([stack]))

    def test_scan_folder_loads_as_the_scan(self) -> None:
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Max_261024008"
            folder.mkdir()
            header = self._stopped_stack(folder)
            self.assertEqual(list_folder_stack_files(folder), [header])
            from_folder = load_dat_folder(folder)
            from_files = load_stacks_from_files([header])
            read_along = with_files_read_along([header])
        self.assertEqual(from_folder.name, "Max_261024008")
        self.assertEqual(from_folder.n_images, 2)
        np.testing.assert_array_equal(from_folder.data, from_files.data)
        self.assertEqual(
            [path.name for path in read_along],
            ["Max_261024008.hdr", "Max_261024008_a000.xim", "Max_261024008_a001.xim"],
        )

    def test_image_size_must_match_the_header(self) -> None:
        with TemporaryDirectory() as tmp:
            header = Path(tmp) / "scan.hdr"
            write_stxm_header(header, x=self.x, y=self.y, energies=[700.0])
            write_xim(Path(tmp) / "scan_a.xim", np.ones((3, 5)))
            with self.assertRaisesRegex(ValueError, "3 × 5.*3 × 4"):
                load_stack_auto(header)

    def test_other_header_files_and_several_regions_are_refused(self) -> None:
        with TemporaryDirectory() as tmp:
            envi = Path(tmp) / "image.hdr"
            envi.write_text("ENVI\nsamples = 4\n")
            with self.assertRaisesRegex(ValueError, "not an STXM header"):
                load_stack_auto(envi)
            header = Path(tmp) / "regions.hdr"
            write_stxm_header(header, x=self.x, y=self.y, energies=[700.0], regions=2)
            with self.assertRaisesRegex(ValueError, "2 spatial regions"):
                load_stack_auto(header)

    def test_a_list_of_points_that_does_not_add_up_is_refused(self) -> None:
        # The number of points became the first of them: a peak went from 708 to 711 eV.
        energies = [713.0, 711.0, 708.0, 707.0]
        with TemporaryDirectory() as tmp:
            header = Path(tmp) / "scan_014.hdr"
            write_stxm_header(header, x=self.x, y=self.y, energies=energies, flags="Image Stack")
            for number in range(4):
                write_xim(Path(tmp) / f"scan_014_a{number:03d}.xim", np.full((3, 4), number + 1))
            text = header.read_text(encoding="latin-1")
            self.assertEqual(load_stack_auto(header).z_coords.tolist(), energies)
            for old, new, axis in (
                ("708.0000", "", "StackAxis"), ("(4, 713", "(5, 713", "StackAxis"), ("(4, 713", "(4.0, 4, 713", "StackAxis"),
                ("707.0000)", "708.0000, 707.0000)", "StackAxis"), ("708.0000", "N/A", "StackAxis"),
                (f"{self.x[1]:.4f}", "", "PAxis"), (f"(3, {self.y[0]:.4f}", f"(4, {self.y[0]:.4f}", "QAxis"),
            ):
                with self.subTest(old=old, new=new):
                    self.assertEqual(text.count(old), 1)
                    header.write_text(text.replace(old, new), encoding="latin-1")
                    with self.assertRaisesRegex(ValueError, f"The points of {axis}.* are not as many numbers as it says"):
                        load_stack_auto(header)
            # Without a count, from an end of the axis on: nothing is missing.
            header.write_text(text.replace("(4, 713", "(713"), encoding="latin-1")
            self.assertEqual(load_stack_auto(header).z_coords.tolist(), energies)

    def test_headers_are_listed_for_import(self) -> None:
        self.assertIn(".hdr", IMPORTABLE_SUFFIXES)
        self.assertIn(".hdr", MATCHABLE_IMAGE_SUFFIXES)


class SoftimaxPtychographyTests(unittest.TestCase):
    """A 4 × 3 grid of points 0.1 µm apart, without the corner (x0 + 0.3,
    y0 + 0.2): 11 points; the counts of a frame are 1000 + 200 i + 30 j at
    point (x0 + 0.1 i, y0 + 0.1 j)."""

    x0, y0, d = -0.15, -0.1, 0.1

    def _write_scan(self, folder: Path, *, with_frames: bool = True) -> Path:
        points = [(i, j) for j in range(3) for i in range(4) if (i, j) != (3, 2)]
        x = np.array([self.x0 + self.d * i for i, _ in points])
        y = np.array([self.y0 + self.d * j for _, j in points])
        counts = np.array([1000 + 200 * i + 30 * j for i, j in points], dtype=np.uint32)
        frames = np.zeros((len(points), 4, 5), dtype=np.uint32)
        frames[:, 0, 0] = counts
        frames[:, 1, 1] = np.iinfo(np.uint32).max  # an invalid pixel
        main = folder / "ptycho_000043.hdf5"
        eiger = folder / "ptycho_000043_eiger.hdf5"
        if with_frames:
            with h5py.File(eiger, "w") as handle:
                handle.create_dataset("entry/instrument/eiger/data", data=frames, chunks=(1, 4, 5))
        with h5py.File(main, "w") as handle:
            entry = handle.create_group("entry1")
            entry.attrs["NX_class"] = "NXentry"
            entry.create_dataset("definition", data=np.array([b"NXstxm"]))
            entry.create_dataset("softimax_experiment_type", data=np.array([b"ptycho"]))
            counter = entry.create_group("counter0")
            counter.attrs.update({"NX_class": "NXdata", "signal": "data"})
            counter.create_dataset("data", data=np.zeros(len(points)))
            counter.create_dataset("sample_x_path", data=x)
            counter.create_dataset("sample_y_path", data=y)
            counter.create_dataset("energy", data=np.array([639.38892112]))
            counter.create_dataset("count_time", data=np.array([0.08]))
            group = entry.create_group("eiger")
            group["data"] = h5py.ExternalLink(eiger.name, "entry/instrument/eiger/data")
            integrals = entry.create_group("eiger_integrals")
            integrals.create_dataset("data", data=np.full((30, 31), np.nan))
        self.counts = counts.astype(np.float64)
        return main

    def test_raw_scan_opens_as_a_transmission_map(self) -> None:
        with TemporaryDirectory() as tmp:
            main = self._write_scan(Path(tmp))
            self.assertTrue(is_softimax_ptycho_file(main))
            stacks = load_all_from_h5(main)
        self.assertEqual(len(stacks), 1)
        stack = stacks[0]
        self.assertEqual(stack.name, "ptycho_000043 transmission")
        # Hull: the 0.3 × 0.2 rectangle without a corner triangle, area
        # 0.06 - 0.005 = 0.055 µm²; 11 points; step √(0.055/11) = 0.1/√2.
        step = self.d / np.sqrt(2)
        np.testing.assert_allclose(stack.x_coords, self.x0 + step * np.arange(5))
        np.testing.assert_allclose(stack.y_coords, self.y0 + step * np.arange(3))
        self.assertEqual((stack.axis_units("x"), stack.axis_units("y")), ("µm", "µm"))
        np.testing.assert_allclose(stack.data_array.coords["z"].values, [639.38892112])
        self.assertEqual(stack.axis_units("z"), "eV")
        # Linear in position, so linear interpolation gives it exactly; the
        # node (x0 + 4 step, y0 + 2 step) lies beyond the missing corner.
        gx, gy = np.meshgrid(stack.x_coords, stack.y_coords)
        expected = 1000 + 200 * (gx - self.x0) / self.d + 30 * (gy - self.y0) / self.d
        expected[2, 4] = np.nan
        np.testing.assert_allclose(stack.data[0], expected, rtol=1e-6)
        # The invalid pixel (the detector type's largest value) is left out.
        np.testing.assert_array_equal(
            stack.data_array.attrs["ptycho_point_counts"], self.counts
        )

    def test_the_units_the_file_names(self) -> None:
        # nm were taken for µm, keV for eV and ms for s.
        with TemporaryDirectory() as tmp:
            main = self._write_scan(Path(tmp))
            wanted = load_stack_auto(main)
            for units, said in (
                (("um", "um", "eV", "s"), ""),
                (("nm", "mm", "keV", "ms"), ""),
                (("micrometer", "µm", "electron_volt", "s"), ""),
                (("furlong", "um", "eV", "s"), "sample_x_path is in furlong: taken as µm"),
                (("um", "um", "Ry", "min"), "energy is in Ry: taken as eV; count_time is in min: taken as s"),
            ):
                sizes = {"nm": 1000.0, "mm": 0.001, "keV": 0.001, "ms": 1000.0}
                with h5py.File(main, "a") as handle:
                    counter = handle["entry1/counter0"]
                    for name, values, unit in zip(
                        ("sample_x_path", "sample_y_path", "energy", "count_time"),
                        (wanted.data_array.attrs["ptycho_point_x_um"], wanted.data_array.attrs["ptycho_point_y_um"],
                         wanted.z_coords, [wanted.data_array.attrs["ptycho_count_time_s"]]),
                        units,
                    ):
                        counter[name][...] = np.asarray(values) * sizes.get(unit, 1.0)
                        counter[name].attrs["units"] = unit
                with self.subTest(units=units):
                    stack = load_stack_auto(main)
                    for axis in "xyz":
                        np.testing.assert_allclose(getattr(stack, f"{axis}_coords"), getattr(wanted, f"{axis}_coords"))
                    self.assertAlmostEqual(stack.data_array.attrs["ptycho_count_time_s"], 0.08)
                    self.assertEqual(import_remarks([stack]), said and f"; {main.name}: {said}")

    def test_points_measured_twice_count_with_their_mean(self) -> None:
        # The interpolation took one of the two counts, now this, now that.
        from pyathina.softimax_ptycho import grid_points

        x, y = (values.ravel().astype(float) for values in np.meshgrid(np.arange(5), np.arange(5)))
        counts = 100.0 + 7.0 * x + 3.0 * y
        once = grid_points(x, y, counts)
        twice = grid_points(np.tile(x, 2), np.tile(y, 2), np.concatenate([counts - 50.0, counts + 50.0]))
        for a, b in zip(once, twice):
            np.testing.assert_allclose(a, b)
        with self.assertRaisesRegex(ValueError, "three scan points"):
            grid_points(np.array([0.0, 1.0, 1.0]), np.array([0.0, 1.0, 1.0]), np.ones(3))

    def test_frames_that_were_never_written_are_no_points(self) -> None:
        # Stopped after two of the three rows: 8 of the 11 frames. The others
        # were taken for zero counts.
        with TemporaryDirectory() as tmp:
            main = self._write_scan(Path(tmp))
            with h5py.File(main.with_name("ptycho_000043_eiger.hdf5"), "a") as handle:
                frames = handle["entry/instrument/eiger/data"][:8]
                del handle["entry/instrument/eiger/data"]
                handle.create_dataset(
                    "entry/instrument/eiger/data", (11, 4, 5), "u4", chunks=(1, 4, 5)
                )[:8] = frames
            stack = load_stack_auto(main)
        # A 0.3 × 0.1 rectangle of 8 points; the counts are linear in it.
        step = np.sqrt(0.03 / 8)
        np.testing.assert_allclose(stack.x_coords, self.x0 + step * np.arange(5))
        np.testing.assert_allclose(stack.y_coords, self.y0 + step * np.arange(2))
        gx, gy = np.meshgrid(stack.x_coords, stack.y_coords)
        expected = 1000 + 200 * (gx - self.x0) / self.d + 30 * (gy - self.y0) / self.d
        np.testing.assert_allclose(stack.data[0], expected, rtol=1e-6)
        self.assertIn("8 of 11 frames are in the file", import_remarks([stack]))

    def _map_of_ten(self, folder: Path, name: str, *, positions=10, tiles=20, last=100, source: str = "", fill: int = 0):
        """A 3 × 3 grid of frames of 1600 counts, and a tenth at the first place:
        ``positions`` of x are written, ``tiles`` halves of the frames, its
        pixels hold ``last``. With a ``source`` the tenth is in that file."""
        folder = folder / name
        folder.mkdir()
        places = np.array([(i, j) for j in range(3) for i in range(3)] + [(0, 0)], dtype=float)
        frames = np.full((10, 4, 4), 100, dtype=np.uint32)
        frames[9] = last
        with h5py.File(folder / "ptycho_014_eiger.hdf5", "w") as h5:
            if source:
                layout = h5py.VirtualLayout((10, 4, 4), "u4")
                layout[:9] = h5py.VirtualSource("first.h5", "counts", (9, 4, 4))
                layout[9:] = h5py.VirtualSource("last.h5", "counts", (1, 4, 4))
                h5.create_virtual_dataset("data", layout, fillvalue=fill)
            else:
                ds = h5.create_dataset("data", frames.shape, "u4", chunks=(1, 2, 4), fillvalue=fill)
                for number in range(tiles):
                    rows = np.s_[number // 2, number % 2 * 2 : number % 2 * 2 + 2]
                    ds[rows] = frames[rows]
        for file, part in (("first.h5", frames[:9]), ("last.h5", frames[9:])) if source else ():
            if file in source.split():
                with h5py.File(folder / file, "w") as h5:
                    h5["counts"] = part
        main = folder / "ptycho_014.hdf5"
        with h5py.File(main, "w") as h5:
            entry = h5.create_group("entry1")
            entry["definition"] = np.array([b"NXstxm"])
            counter = entry.create_group("counter0")
            x = counter.create_dataset("sample_x_path", (10,), "f8", chunks=(1,), fillvalue=fill)
            x[:positions] = places[:positions, 0]
            counter["sample_y_path"] = places[:, 1]
            counter.create_dataset("energy", (1,), "f8")  # made, and never written
            entry.create_group("eiger")["data"] = h5py.ExternalLink("ptycho_014_eiger.hdf5", "data")
        return load_stack_auto(main)

    def test_a_point_that_was_not_measured_whole_is_left_out(self) -> None:
        # Each was counted as the second measurement of the first point.
        whole = np.iinfo(np.uint32).max
        with TemporaryDirectory() as tmp:
            for number, (given, value, said) in enumerate((
                ({}, 1600.0, ""),
                ({"last": 0}, 800.0, ""),  # no light is a measurement
                ({"positions": 9}, 1600.0, "1 of 10 points are left out: they have no position"),
                ({"positions": 9, "fill": 5}, 1600.0, "1 of 10 points are left out: they have no position"),
                ({"tiles": 18}, 1600.0, "9 of 10 frames are in the file (the others were never written)"),
                ({"tiles": 19}, 1600.0, "1 of 10 frames are left out: only a part of them was written"),
                ({"tiles": 19, "fill": 700}, 1600.0, "1 of 10 frames are left out: only a part of them was written"),
                ({"last": whole}, 1600.0, "1 of 10 frames are left out: they have no valid pixel"),
                ({"source": "first.h5 last.h5", "last": 0}, 800.0, ""),
                ({"source": "first.h5"}, 1600.0,
                 "1 of 10 frames are left out: last.h5 is not there or cannot be read"),
            )):
                with self.subTest(given=given):
                    stack = self._map_of_ten(Path(tmp), f"scan_{number}", **given)
                    self.assertEqual((stack.data[0, 0, 0], stack.x_coords.max() < 2.01), (value, True))
                    self.assertEqual(import_remarks([stack]), said and f"; ptycho_014.hdf5: {said}")
                    self.assertEqual(stack.axis_units("z"), "index")  # not 0 eV
            with self.assertRaisesRegex(ValueError, "first.h5 and 1 more are not there"):
                self._map_of_ten(Path(tmp), "nothing", source="neither")

    def test_a_dataset_asked_for_by_path_opens_as_itself(self) -> None:
        with TemporaryDirectory() as tmp:
            main = self._write_scan(Path(tmp))
            self.assertEqual(load_stack_auto(main).name, "ptycho_000043 transmission")
            raw = load_stack_from_h5(main, dataset_path="/entry1/eiger_integrals/data")
            read_along = with_files_read_along([main])
        self.assertEqual(raw.data.shape, (1, 30, 31))
        self.assertEqual(
            [path.name for path in read_along],
            ["ptycho_000043.hdf5", "ptycho_000043_eiger.hdf5"],
        )

    def test_browsing_shows_the_map_and_not_the_frames(self) -> None:
        with TemporaryDirectory() as tmp:
            main = self._write_scan(Path(tmp))
            [item] = load_browsable_experiment(main).items()
            [loaded] = load_all_from_h5(main)
        self.assertEqual(item.name, "ptycho_000043 transmission")
        np.testing.assert_array_equal(item.stack.data, loaded.data)

    def test_missing_detector_file_is_named(self) -> None:
        with TemporaryDirectory() as tmp:
            main = self._write_scan(Path(tmp), with_frames=False)
            with self.assertRaisesRegex(ValueError, "ptycho_000043_eiger.hdf5"):
                load_all_from_h5(main)

    def test_a_detector_file_that_cannot_be_read_is_not_missing(self) -> None:
        # "Which is not beside it", said of a file that is there.
        with TemporaryDirectory() as tmp:
            main = self._write_scan(Path(tmp))
            eiger = main.with_name("ptycho_000043_eiger.hdf5")
            eiger.write_bytes(eiger.read_bytes()[:-100])
            with self.assertRaisesRegex(ValueError, "eiger.hdf5, which cannot be read: it is not whole"):
                load_all_from_h5(main)
            eiger.unlink()
            with self.assertRaisesRegex(ValueError, "eiger.hdf5, which is not beside it"):
                load_all_from_h5(main)

    def test_other_nxstxm_files_are_not_taken_for_ptychography(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stxm.hdf5"
            with h5py.File(path, "w") as handle:
                entry = handle.create_group("entry1")
                entry.create_dataset("definition", data=np.array([b"NXstxm"]))
                entry.create_dataset("counter0/data", data=np.ones((4, 5)))
            self.assertFalse(is_softimax_ptycho_file(path))


if __name__ == "__main__":
    unittest.main()
