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


if __name__ == "__main__":
    unittest.main()
