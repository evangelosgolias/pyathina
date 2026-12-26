"""Headless alignment: ``python -m pyathina.batch_align``."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter

from pyathina import batch_align


class BatchAlignTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        base = gaussian_filter(np.random.default_rng(1).normal(size=(60, 64)), 2)
        self.stack = np.stack([base, np.roll(base, (3, -2), axis=(0, 1))]).astype(np.float32)
        np.save(self.folder / "in.npy", self.stack)

    def run_main(self, output: str, *options: str) -> tuple[int, str]:
        """The exit code, and what was said."""
        said = io.StringIO()
        with contextlib.redirect_stderr(said):
            try:
                code = batch_align.main([
                    str(self.folder / "in.npy"), str(self.folder / output),
                    "--method", "correlation", "--workers", "1", *options,
                ])
            except SystemExit as exc:
                code = exc.code
        return code, said.getvalue()

    def test_a_stack_is_aligned(self) -> None:
        for mode in ("nearest", "constant", "reflect", "mirror", "wrap"):
            with self.subTest(mode=mode):
                self.assertEqual(self.run_main("out.npy", "--mode", mode)[0], 0)
                aligned = np.load(self.folder / "out.npy")
                np.testing.assert_allclose(aligned[1, 6:-6, 6:-6], self.stack[0, 6:-6, 6:-6], atol=0.03)

    def test_a_wrong_option_is_refused_before_the_run(self) -> None:
        # An unknown border mode gave the stack back uncorrected, with exit
        # code 0; a name it cannot write, an error after the whole run.
        with patch.object(batch_align, "load_stack_auto") as load:
            code, said = self.run_main("out.npy", "--mode", "edge")
            self.assertEqual(code, 2)
            self.assertIn("invalid choice: 'edge'", said)
            for name in ("out.h5", "out"):
                code, said = self.run_main(name)
                self.assertEqual(code, 2)
                self.assertIn("must end with .tif, .tiff or .npy", said)
        load.assert_not_called()
        self.assertEqual([path.name for path in self.folder.iterdir()], ["in.npy"])

    def test_several_automatic_rois_refuse_what_they_cannot_do(self) -> None:
        # The method became correlation and the rotation was left out, silently.
        automatic = ("--auto-roi", "--auto-roi-size", "24")
        with patch.object(batch_align, "load_stack_auto") as load:
            for options in (
                ("--method", "image_registration"),
                ("--method", "feature_registration"),
                ("--allow-rotation",),
                ("--allow-scale",),
                ("--allow-skew",),
            ):
                code, said = self.run_main("out.npy", *automatic, *options)
                self.assertEqual(code, 2)
                self.assertIn(f"cannot use {' '.join(options)};", said)
        load.assert_not_called()
        for options, model in (
            (("--method", "correlation"), "multi_roi_correlation"),
            (("--method", "phase_correlation"), "multi_roi_phase_correlation"),
            (("--method", "image_registration", "--allow-rotation", "--auto-roi-count", "1"), "euclidean"),
        ):
            code, said = self.run_main("out.npy", *automatic, *options)
            self.assertEqual(code, 0)
            self.assertIn(model, said.splitlines()[-1])

    def test_a_method_that_only_shifts_refuses_the_rest(self) -> None:
        # The stack was only shifted, without a word about the rotation.
        with patch.object(batch_align, "load_stack_auto") as load:
            for method in ("correlation", "phase_correlation"):
                for options in (("--allow-rotation",), ("--allow-scale", "--allow-skew")):
                    for one_roi in ((), ("--auto-roi", "--auto-roi-count", "1")):
                        code, said = self.run_main("out.npy", "--method", method, *options, *one_roi)
                        self.assertEqual(code, 2)
                        self.assertIn(
                            f"--method {method} only shifts the layers, and cannot use {', '.join(options)};", said
                        )
        load.assert_not_called()
        code, said = self.run_main("out.npy", "--method", "feature_registration", "--allow-rotation")
        self.assertEqual(code, 0)

    def test_the_method_when_none_is_given(self) -> None:
        source, target = str(self.folder / "in.npy"), str(self.folder / "out.npy")
        for options, model in (((), "translation"), (("--auto-roi", "--auto-roi-size", "24"), "multi_roi_correlation")):
            said = io.StringIO()
            with contextlib.redirect_stderr(said):
                self.assertEqual(batch_align.main([source, target, "--workers", "1", *options]), 0)
            self.assertIn(model, said.getvalue().splitlines()[-1])

    def test_a_type_that_cannot_hold_the_values_is_refused(self) -> None:
        # 70000 counts became 4464, -100 became 65436: exit code 0.
        pattern = np.round(self.stack / np.abs(self.stack).max() * 100)
        gap = pattern + 200
        gap[1, 3, 4] = np.nan
        for name, values, dtype, said_range in (
            ("negative", pattern, "uint16", f"{pattern.min():.0f} to {pattern.max():.0f}"),
            ("large", pattern + 70000, "uint16", f"{pattern.min() + 70000:.0f} to {pattern.max() + 70000:.0f}"),
            ("large, half", pattern + 70000, "float16", f"{pattern.min() + 70000:.0f} to "),
            ("8 bits", pattern + 200, "uint8", f"to {pattern.max() + 200:.0f}"),
            ("a gap", gap, "uint16", "NaN"),
        ):
            with self.subTest(name):
                np.save(self.folder / "in.npy", values.astype(np.float32))
                code, said = self.run_main("out.npy", "--dtype", dtype)
                self.assertEqual(code, 2, said)
                self.assertIn(f"--dtype {dtype} cannot hold the values of the file", said)
                self.assertIn(said_range, said)
                self.assertFalse((self.folder / "out.npy").exists())

    def test_a_type_that_holds_the_values_is_used(self) -> None:
        counts = np.round(self.stack / np.abs(self.stack).max() * 100) + 200
        counts[0, 0, 0], counts[0, 0, 1] = 0, 65535  # the limits themselves
        for values, dtype, fractions in (
            (counts, "uint16", False), (counts + 0.25 * (counts < 65535), "uint16", True),
            (counts, "int32", False), (counts + 1j, "uint16", False),
        ):
            with self.subTest(dtype, fractions=fractions):
                np.save(self.folder / "in.npy", values)
                code, said = self.run_main("out.npy", "--dtype", dtype)
                self.assertEqual(code, 0, said)
                self.assertEqual("drops the fractions" in said, fractions)
                aligned = np.load(self.folder / "out.npy")
                self.assertEqual(aligned.dtype, np.complex64 if np.iscomplexobj(values) else np.dtype(dtype))
                np.testing.assert_array_equal(aligned[0].real, np.trunc(values[0].real))

    def test_the_limits_of_a_type_are_held(self) -> None:
        # A file of 64-bit whole numbers with the least or the largest of them
        # was refused as int64; so was 65510 as float16, which rounds to its
        # largest value, 65504 (65520 is the first that becomes infinite).
        counts = (np.round(self.stack / np.abs(self.stack).max() * 100) + 200).astype(np.int64)
        for dtype, corners in (("int64", (np.iinfo(np.int64).min, np.iinfo(np.int64).max)), ("uint64", (0, np.iinfo(np.uint64).max))):
            values = counts.astype(dtype)
            values[0, 0, :2] = corners
            with self.subTest(dtype):
                np.save(self.folder / "in.npy", values)
                code, said = self.run_main("out.npy", "--dtype", dtype)
                self.assertEqual(code, 0, said)
                aligned = np.load(self.folder / "out.npy")
                self.assertEqual(aligned.dtype, np.dtype(dtype))
                self.assertEqual(tuple(int(value) for value in aligned[0, 0, :2]), tuple(int(value) for value in corners))
        for largest, held in ((65510.0, True), (65519.0, True), (65520.0, False), (-65519.0, True), (-65520.0, False)):
            with self.subTest(largest=largest):
                values = np.full((2, 6, 7), 100.0)
                values[1, 2, 3] = largest
                self.assertEqual(np.isfinite(values.astype(np.float16)).all(), held)
                beyond, _fractions = batch_align._what_the_type_loses(values, np.dtype(np.float16))
                self.assertEqual(beyond == "", held, beyond)

    def test_a_missing_folder_is_refused_before_the_run(self) -> None:
        # All frames were aligned, and then nothing could be saved.
        missing = str(self.folder / "missing" / "x.npy")
        with patch.object(batch_align, "load_stack_auto") as load:
            for output, options in (
                (missing, ()),
                ("out.npy", ("--save-shifts", missing)),
                ("out.npy", ("--save-transforms", missing)),
                ("out.npy", ("--auto-roi", "--save-auto-roi", missing)),
            ):
                code, said = self.run_main(output, *options)
                self.assertEqual(code, 2)
                self.assertIn(f"there is no folder {self.folder / 'missing'} to save x.npy in", said)
        load.assert_not_called()

    def test_a_roi_outside_the_image_is_refused(self) -> None:
        # The images are 64 wide and 60 high; the whole image was used.
        with patch.object(batch_align, "align_stack_to_reference") as align:
            for roi in ("64 5 10 10", "5 60 10 10", "-30 -30 20 20", "5 5 0 0"):
                code, said = self.run_main("out.npy", "--roi", *roi.split())
                self.assertEqual(code, 2)
                self.assertIn(f"--roi {roi} (X Y W H) leaves no region in images of 64 x 60 pixels", said)
        align.assert_not_called()
        # Partly inside: the part inside, as before.
        self.assertEqual(self.run_main("out.npy", "--roi", "30", "30", "90", "90")[0], 0)

    def test_wrap_goes_round_the_edges(self) -> None:
        # One row and one column were left out at the border by the two
        # correlations; the registrations were right.
        for method in ("correlation", "phase_correlation", "image_registration"):
            with self.subTest(method):
                self.assertEqual(self.run_main("out.npy", "--mode", "wrap", "--method", method)[0], 0)
                aligned = np.load(self.folder / "out.npy")
                np.testing.assert_allclose(aligned[1], self.stack[0], atol=0.03)

    def test_a_border_value_the_images_cannot_have_is_refused(self) -> None:
        # NaN became 0 counts, 70000 became 65535: a border like data.
        np.save(self.folder / "in.npy", np.rint(self.stack * 1000 + 5000).astype(np.uint16))
        constant = ("--mode", "constant", "--dtype", "uint16")
        for value in ("nan", "70000", "-1", "0.5", "inf"):
            with self.subTest(value):
                code, said = self.run_main("out.npy", *constant, "--cval", value)
                self.assertEqual(code, 2)
                self.assertIn(f"--cval {value} is no value of the images, which are uint16", said)
                self.assertFalse((self.folder / "out.npy").exists())
        self.assertEqual(self.run_main("out.npy", *constant, "--cval", "65535")[0], 0)
        self.assertEqual(int(np.load(self.folder / "out.npy")[1].max()), 65535)
        self.assertEqual(self.run_main("out.npy", "--mode", "constant", "--cval", "nan")[0], 0)  # float32
        self.assertTrue(np.isnan(np.load(self.folder / "out.npy")[1]).any())

    def test_diagnostics_of_no_automatic_roi_are_refused(self) -> None:
        code, said = self.run_main("out.npy", "--save-auto-roi", str(self.folder / "roi.json"))
        self.assertEqual(code, 2)
        self.assertIn("--save-auto-roi", said.splitlines()[-1])
        self.assertFalse((self.folder / "out.npy").exists())


if __name__ == "__main__":
    unittest.main()
