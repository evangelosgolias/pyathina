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


if __name__ == "__main__":
    unittest.main()
