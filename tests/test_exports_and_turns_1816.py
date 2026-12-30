"""Exports that fail, quarter turns, and what Check compares: from a review of 1.81.6."""

import errno
import os
import shutil
import tempfile
import unittest
from contextlib import suppress
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QApplication

from pyathina import export_dialogs
from pyathina.experiment import Experiment
from pyathina.figure_export import write_whole
from pyathina.history_macro import compared
from pyathina.image_export import export_image_item, metadata_file
from pyathina.image_operations import rotate_stack
from pyathina.models import ImageStack
from pyathina.notebook_page import write_markdown
from pyathina.tiff_export import replaced_together, replaced_when_whole
from tests.qt_cleanup import dispose
from tests.test_console_steps import _Console, stack_of

APP = QApplication.instance() or QApplication([])
FULL = OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))


def image(name: str, values=None):
    values = np.arange(12.0).reshape(1, 3, 4) if values is None else values
    return Experiment().add_stack(ImageStack(values, name=name), name=name)


def contents(folder: Path) -> dict[str, bytes]:
    return {str(path.relative_to(folder)): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()}


class FailedExportTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_where_no_file_can_be_made(self) -> None:
        """Written straight over the old one, that was lost with a full disk."""
        path = self.folder / "scan.csv"
        with patch("pyathina.tiff_export.can_make", return_value=False), patch("pyathina.figure_export.can_make", return_value=False):
            path.write_bytes(b"the old one")
            with self.assertRaises(OSError), replaced_when_whole(path) as beside:
                beside.write_bytes(b"half")
                raise FULL
            self.assertEqual(contents(self.folder), {"scan.csv": b"the old one"})
            write_whole(path, b"new")
            self.assertEqual(contents(self.folder), {"scan.csv": b"new"})
            # The disk is full when the new content is put into the old file.
            real, calls = shutil.copyfile, []

            def copyfile(source, target, **options):
                calls.append(target)
                if len(calls) == 2:
                    Path(target).write_bytes(b"ha")
                    raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(target))
                return real(source, target, **options)

            for write in (lambda: write_whole(path, b"newer"), lambda: export_image_item(image("Co"), path, format_name="TIFF", scope="image")):
                calls.clear()
                with patch("shutil.copyfile", copyfile), self.assertRaises(OSError) as raised:
                    write()
                self.assertEqual(Path(raised.exception.filename).name, "scan.csv")
                self.assertEqual(contents(self.folder), {"scan.csv": b"new"})

    def test_a_picture_and_its_metadata_are_one_export(self) -> None:
        for form in ("PNG", "JPEG", "PDF"):
            path = self.folder / f"scan.{form.lower()}"
            for there in (False, True):  # a first export, and one over another
                if there:
                    export_image_item(image("Fe"), path, format_name=form, scope="image")
                before = contents(self.folder)
                real = os.replace

                def replace(source, target):  # one of the two is held by another program
                    if target.name == held and source.name not in put:
                        raise OSError(errno.EBUSY, "in use", str(target))
                    put.append(target.name)
                    real(source, target)

                for held in (path.name, metadata_file(path).name, ""):
                    put = []
                    failure = patch("pyathina.tiff_export.os.replace", replace) if held else patch.object(Path, "write_text", side_effect=FULL)
                    with self.subTest(form, there=there, held=held), failure, self.assertRaises(OSError) as raised:
                        export_image_item(image("Co", np.ones((1, 3, 4))), path, format_name=form, scope="image")
                    self.assertEqual(contents(self.folder), before)
                    if held:  # the file that is held is named
                        self.assertEqual(Path(raised.exception.filename).name, held)
            export_image_item(image("Co"), path, format_name=form, scope="image")
            self.assertIn('"name": "Co"', metadata_file(path).read_text(encoding="utf-8"))

    def test_what_another_program_wrote_meanwhile_stays(self) -> None:
        for there in (True, False):
            with self.subTest(there=there):
                paths = [self.folder / f"{there}{number}.png" for number in (1, 2)]
                for path in paths:
                    if there:
                        path.write_bytes(b"old")
                with self.assertRaises(OSError), replaced_together(*paths) as besides:
                    besides[0].write_bytes(b"half")
                    paths[0].write_bytes(b"of another program")
                    raise FULL
                self.assertEqual(paths[0].read_bytes(), b"of another program")
                self.assertEqual(paths[1].exists(), there)

    def test_a_folder_is_no_file_to_replace(self) -> None:
        folder = self.folder / "run.png"
        folder.mkdir()
        (folder / "measurement.dat").write_bytes(b"data")
        before = contents(self.folder)
        with self.assertRaises(IsADirectoryError):
            export_image_item(image("Fe"), folder, format_name="PNG", scope="image")
        self.assertEqual(contents(self.folder), before)

    def test_the_error_names_the_file_of_the_user(self) -> None:
        paths = [self.folder / name for name in ("scan.png", "scan.json")]
        paths[1].write_bytes(b"old")
        full = OSError(errno.ENOSPC, "full", "/somewhere/.hidden")
        for destinations in (paths, paths[1:]):
            with patch("pyathina.tiff_export.can_make", side_effect=full):
                with self.assertRaises(OSError) as raised, replaced_together(*destinations):
                    pass
            self.assertEqual(Path(raised.exception.filename).name, "scan.json")
        self.assertEqual(contents(self.folder), {"scan.json": b"old"})

    def test_a_failure_at_any_step(self) -> None:
        """Each move, copy or deletion fails once: all files are the old or all the new ones."""
        for closed in (False, True):
            for there in (True, False):
                if closed and not there:
                    continue
                for number in range(1, 12):
                    paths = [self.folder / name for name in ("a.png", "b.json", "c.txt")]
                    for path in paths:
                        path.write_bytes(b"old") if there else path.unlink(missing_ok=True)
                    before, calls = contents(self.folder), []

                    def failing(real):
                        def action(*given, **named):
                            calls.append(given)
                            if len(calls) == number:
                                raise OSError(errno.EIO, "failed", str(given[-1]))
                            return real(*given, **named)
                        return action

                    with (
                        patch("pyathina.tiff_export.can_make", return_value=False) if closed else suppress(),
                        patch("pyathina.tiff_export.os.replace", failing(os.replace)),
                        patch("pyathina.tiff_export.shutil.copyfile", failing(shutil.copyfile)),
                        suppress(OSError),
                    ):
                        with replaced_together(*paths) as besides:
                            for beside in besides:
                                beside.write_bytes(b"new")
                    with self.subTest(closed=closed, there=there, number=number):
                        self.assertIn(contents(self.folder), (before, {path.name: b"new" for path in paths}))

    def test_the_only_good_copy_is_kept_and_named(self) -> None:
        path = self.folder / "scan.csv"
        path.write_bytes(b"the old one")
        real, calls = shutil.copyfile, []

        def copyfile(source, target, **options):  # the drive is gone while the file is written
            calls.append(target)
            if len(calls) > 1:
                raise OSError(errno.EIO, "gone", str(target))
            return real(source, target, **options)

        with patch("pyathina.tiff_export.can_make", return_value=False), patch("shutil.copyfile", copyfile):
            with self.assertRaisesRegex(OSError, "what it held is in ") as raised, replaced_when_whole(path) as beside:
                beside.write_bytes(b"new")
        kept = Path(raised.exception.strerror.rpartition("what it held is in ")[2])
        self.addCleanup(shutil.rmtree, kept.parent)
        self.assertEqual(kept.read_bytes(), b"the old one")

    def test_the_file_to_write_is_there(self) -> None:
        """The export of a graph as HDF5 asks whether it is the old file."""
        path = self.folder / "graph.h5"
        path.write_bytes(b"old")
        for makes in (True, False):
            with patch("pyathina.tiff_export.can_make", return_value=False) if not makes else suppress():
                with replaced_when_whole(path) as beside:
                    self.assertFalse(path.samefile(beside))
                    beside.write_bytes(b"new")
        self.assertEqual(contents(self.folder), {"graph.h5": b"new"})

    def test_a_notebook_and_its_pictures_are_one_export(self) -> None:
        path = self.folder / "notes.md"
        write_markdown(path, "Notes", "![](fig.png)", {"fig.png": b"old"})
        before = contents(self.folder)
        real, places = os.replace, []

        def replace(source, target):
            places.append(target)
            if len(places) == 2:
                raise OSError(errno.EBUSY, "in use", str(target))
            real(source, target)

        with patch("pyathina.tiff_export.os.replace", replace), self.assertRaises(OSError):
            write_markdown(path, "Notes", "other ![](fig.png)", {"fig.png": b"new"})
        self.assertEqual(contents(self.folder), before)

    def test_the_metadata_of_another_picture_are_not_replaced_unasked(self) -> None:
        for form, suffix in (("PNG", ".png"), ("TIFF", ".tiff")):
            path = self.folder / f"scan{suffix}"
            for picture, metadata in ((False, False), (False, True), (True, True), (True, False)):
                path.unlink(missing_ok=True)
                metadata_file(path).unlink(missing_ok=True)
                if picture:
                    path.write_bytes(b"picture")
                if metadata:
                    metadata_file(path).write_bytes(b"metadata")
                asked = []
                dialog = export_dialogs.DatasetImageExportDialog(path, stack_size=1)
                self.addCleanup(dispose, dialog)
                dialog.cmb_format.setCurrentIndex(dialog.cmb_format.findText(form))
                dialog.edit_path.setText(str(path))
                with patch.object(export_dialogs, "ask_replace_file", lambda _parent, file: asked.append(file.name)):
                    dialog.accept()
                wanted = [path.name] if picture else [metadata_file(path).name] if metadata and form != "TIFF" else []
                with self.subTest(form, picture=picture, metadata=metadata):
                    self.assertEqual(asked, wanted)
                    self.assertEqual(bool(dialog.result()), not wanted)


class ConsoleExportTests(_Console, unittest.TestCase):
    def test_the_console_does_not_replace_them_either(self) -> None:
        self.experiment.add_stack(stack_of(np.ones((1, 3, 4)), "Fe"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "scan.png")
            metadata_file(path).write_bytes(b"of another picture")
            self.assertIn("scan.png.metadata.json is there already", self.line(f"Export(Fe, {str(path)!r})"))
            self.assertEqual(contents(Path(folder)), {"scan.png.metadata.json": b"of another picture"})
            self.line(f"Export(Fe, {str(path)!r}, overwrite=True)")
            self.assertIn('"name": "Fe"', metadata_file(path).read_text(encoding="utf-8"))


def plane(rows: int, columns: int, y_step: float, x_step: float) -> ImageStack:
    """Each pixel holds 10 x + y of its place."""
    y, x = np.arange(rows) * y_step, np.arange(columns) * x_step
    return ImageStack.from_xarray(xr.DataArray(
        (10 * x + y[:, None])[None], dims=("z", "y", "x"),
        coords={"z": [0.0], "y": ("y", y, {"units": "µm"}), "x": ("x", x, {"units": "µm"})},
    ), name="Fe")


class QuarterTurnTests(unittest.TestCase):
    def test_no_empty_border(self) -> None:
        # Just below a whole number of steps, the first and last lay outside: two columns are inside.
        for rows, columns in ((400, 2), (200, 1), (399, 2), (600, 3), (601, 4)):
            with self.subTest(rows=rows):
                there = self.check(rows, 5, 1.0, 200.0, 90)
                self.assertEqual((there.shape[1], there.all()), (columns, True))
        # Coordinates written with three decimals: whole pixels move.
        for dx in (0.063932, 0.0517):
            source = plane(128, 1025, 1.0, 1.0)
            x, y = (np.round(step * np.arange(size), 3) for step, size in ((dx, 1025), (2 * dx, 128)))
            source.data_array = source.data_array.assign_coords(x=("x", x, {"units": "µm"}), y=("y", y, {"units": "µm"}))
            there = np.isfinite(rotate_stack(source, 90).data[0])
            self.assertTrue(there.all(), (there.shape, there.any(0).sum(), there.any(1).sum()))
        # That must not hide a real difference: 1.8 rows beside the place on the axis.
        for rows in (199, 202, 204):
            y, x = np.round(1.003 * np.arange(rows), 2), 200.0 * np.arange(5)
            source = ImageStack.from_xarray(xr.DataArray(
                np.repeat(y[None, :, None], 5, axis=2), dims=("z", "y", "x"),
                coords={"z": [0.0], "y": ("y", y, {"units": "µm"}), "x": ("x", x, {"units": "µm"})},
            ), name="Fe")
            turned = rotate_stack(source, 90)
            values, places = turned.data[0][400], np.asarray(turned.x_coords)
            there = np.isfinite(values)
            self.assertTrue(there.any())
            np.testing.assert_allclose(values[there], (places - places.mean() + y[-1] / 2)[there], atol=0.03)

    def check(self, rows, columns, y_step, x_step, angle) -> np.ndarray:
        source = plane(rows, columns, y_step, x_step)
        turned = rotate_stack(source, angle)
        # A plane is exact under linear interpolation: turned about the centre.
        x, y = np.meshgrid(*(one - (one[0] + one[-1]) / 2 for one in (turned.x_coords, turned.y_coords)))
        way = 1 if angle > 0 else -1  # x increasing to the right, y down: counter-clockwise
        middle_x, middle_y = (columns - 1) * x_step / 2, (rows - 1) * y_step / 2
        wanted = 10 * (middle_x - way * y) + middle_y + way * x
        there = np.isfinite(turned.data[0])
        np.testing.assert_allclose(turned.data[0][there], wanted[there], atol=1e-6 * max(1.0, float(np.abs(wanted).max())))
        return there

    def test_pixels_are_taken_where_the_axes_say(self) -> None:
        # 204 rows at 1 µm under columns of 200 µm: 1.5 rows beside the place on the axis.
        for rows in (199, 200, 201, 202, 204, 205, 401, 404):
            for angle in (90, -90):
                with self.subTest(rows=rows, angle=angle):
                    there = self.check(rows, 5, 1.0, 200.0, angle)
                    self.assertTrue(there.any())
                    if 0 <= (rows - 1) % 200 <= 3:
                        self.assertTrue(there.all())

    def test_an_image_narrower_than_a_step(self) -> None:
        for rows, columns, y_step, x_step, shape in ((3, 9, 1, 3, (25, 1)), (9, 3, 3, 1, (1, 25)), (2, 6, 1, 1.5, (9, 1))):
            for angle in (90, -90):
                with self.subTest(rows=rows, columns=columns, angle=angle):
                    there = self.check(rows, columns, y_step, x_step, angle)
                    self.assertEqual(there.shape, shape)
                    self.assertGreaterEqual(there.sum(), there.size - 2)
        self.assertTrue(np.isfinite(rotate_stack(plane(3, 9, 1, 3), 89).data).any())

    def test_steps_known_to_their_rounding(self) -> None:
        # Two alike but for the tenth digit: whole pixels move.
        source = plane(301, 401, 0.05 * (1 + 1e-10), 0.05)
        turned = rotate_stack(source, 90)
        self.assertEqual(turned.shape2d, (401, 301))
        np.testing.assert_array_equal(turned.data[0], np.rot90(source.data[0]))


class CheckTests(unittest.TestCase):
    def verdict(self, ours, theirs, *, z=None, other_z=None) -> tuple[bool, str]:
        item = image("scan", np.asarray(ours))
        theirs = item.stack.data_array.copy(data=np.asarray(theirs))
        if z is not None:
            item.stack.data_array = item.stack.data_array.assign_coords(z=np.asarray(z))
            theirs = theirs.assign_coords(z=np.asarray(z if other_z is None else other_z))
        return compared(item, theirs)

    def test_an_axis_of_times(self) -> None:
        values = np.ones((5, 3, 4))
        for begin in (0.0, 1.7e9, -1.7e9):
            for step in (0.02, 1.0, 60.0):
                z = begin + step * np.arange(5)
                for shift, same in ((0.0, True), (0.1 * step, False), (3 * step, False)):
                    with self.subTest(begin=begin, step=step, shift=shift):
                        self.assertEqual(self.verdict(values, values, z=z, other_z=z + shift)[0], same)
        for z in (np.full(5, 1.7e9), np.array([1.7e9, np.nan, 1.7e9 + 1, np.nan, 1.7e9 + 2]), np.array([1.0, 2.0, 3.0, 4.0, np.inf])):
            self.assertTrue(self.verdict(values, values, z=z)[0])
            self.assertFalse(self.verdict(values, values, z=z, other_z=z + 3)[0])
        # Rounding of an axis that was calculated in another way.
        z = np.linspace(700.0, 730.0, 301)[:5]
        self.assertTrue(self.verdict(values, values, z=z, other_z=700.0 + 0.1 * np.arange(5))[0])
        self.assertTrue(self.verdict(values, values, z=np.full(5, 700.0))[0])

    def test_complex_values_with_one_part_missing(self) -> None:
        for real in (3.0, np.nan, np.inf):
            for imaginary in (7.0, np.nan, -np.inf):
                values = np.empty((2, 3, 4), dtype=complex)
                values.real, values.imag = real, imaginary
                with self.subTest(real=real, imaginary=imaginary):
                    self.assertTrue(self.verdict(values, values.copy())[0])
                    self.assertEqual(self.verdict(values, values.conj())[0], bool(np.isnan(imaginary)))
                    self.assertEqual(self.verdict(values, -values.conj())[0], bool(np.isnan(real)))
        for one, other in ((complex(np.nan, 7), complex(3, np.nan)), (complex(np.nan, 7), complex(np.nan, np.nan))):
            self.assertIn("in one of them only", self.verdict(np.full((1, 2, 2), one), np.full((1, 2, 2), other))[1])
        self.assertTrue(self.verdict(np.full((1, 2, 2), complex(np.nan, 0.3)), np.full((1, 2, 2), complex(np.nan, 0.1 + 0.2)))[0])
        one, other = np.full((1, 2, 2), complex(np.nan, 7)), np.full((1, 2, 2), complex(np.nan, -7))
        self.assertEqual(self.verdict(one, other)[1], "Not the same: 4 of 4 values of scan differ, by up to 14.")
        self.assertIn("have a value in one of them only", self.verdict(one, np.ones((1, 2, 2), complex))[1])


if __name__ == "__main__":
    unittest.main()
