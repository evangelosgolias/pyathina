"""Drift correction that is stopped, and what it may take of the memory."""

from __future__ import annotations

import os
import unittest
from concurrent.futures import as_completed
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_info

from pyathina import drift, processing
from pyathina.experiment import Experiment
from pyathina.models import ImageStack
from pyathina.scripting import PyAthinaSession
from pyathina.thread_limits import one_matrix_thread
from pyathina.wave_console import WaveConsole


def _drifting(layers: int, side: int = 96, sign: int = 1) -> ImageStack:
    rng = np.random.default_rng(3)
    field = gaussian_filter(rng.standard_normal((side + 16, side + 16)), 3)
    field /= field.std()
    return ImageStack(np.stack([
        1000 + sign * 60 * field[i % 8:i % 8 + side, i % 4:i % 4 + side] + 5 * rng.standard_normal((side, side))
        for i in range(layers)
    ]).astype(np.float32), name="s")


class _Stopped(BaseException):
    """What the window's Cancel raises in the work."""


class CancelTests(unittest.TestCase):
    def _measured_after_a_stop(self, function: str, **options) -> int:
        """How many of 40 layers ``function`` still worked on, stopped at its first ones."""
        calls = []
        real = getattr(processing, function)

        def counted(*args, **kwargs):
            calls.append(1)
            return real(*args, **kwargs)

        def progress(_done: int, _total: int) -> None:
            if len(calls) >= 2:
                raise _Stopped

        with mock.patch.object(processing, function, counted), mock.patch.object(drift, "available_worker_count", lambda: 2):
            with self.assertRaises(_Stopped):
                drift.corrected(_drifting(40), progress=progress, **options)
        return len(calls)

    def test_the_layers_left_are_not_measured(self) -> None:
        self.assertLess(self._measured_after_a_stop("_align_single_image", region="all"), 10)
        self.assertLess(self._measured_after_a_stop("_align_single_multi_roi_translation"), 10)
        # (On another image: the edges, which are measured as a stack of their own.)
        self.assertLess(self._measured_after_a_stop("_align_single_image", reference=_drifting(1, sign=-1)), 10)

    def test_the_layers_measured_another_way_can_be_stopped(self) -> None:
        """Those that no region measured, by the whole image: all of them, here."""
        blank = _drifting(30)
        blank.data[1:] = np.random.default_rng(1).normal(1000, 5, blank.data[1:].shape)
        told = []

        def progress(done: int, total: int) -> None:
            told.append(done)
            if len(told) == 33:  # each was measured in the regions, the work is not at its end
                self.assertLess(done, total)
                raise _Stopped

        with self.assertRaises(_Stopped):
            processing.align_stack_multi_roi_translation(
                blank.data, [(0, 0, 60, 60), (30, 30, 60, 60)], num_workers=2, progress_callback=progress
            )

    def test_the_bar_moves_from_the_start_when_the_reference_is_another_image(self) -> None:
        told = []
        done = drift.corrected(_drifting(6), reference=_drifting(1, sign=-1), progress=lambda at, total: told.append((at, total)))
        self.assertEqual(told, sorted(told))
        self.assertEqual({total for _at, total in told}, {100})
        self.assertLess(told[0][0], 5)
        self.assertEqual(told[-1][0], 100)
        self.assertGreater(len(told), 20)
        np.testing.assert_allclose(done.shifts, [(i % 8, i % 4) for i in range(6)], atol=0.1)


class CheckedAgainstTheNeighboursTests(unittest.TestCase):
    """The second part of the work, where the layers are not known to a tenth of a pixel."""

    WAYS = (
        {"method": "registration"}, {"method": "registration", "step_by_step": True},
        {"region": "all"}, {"region": "all", "step_by_step": True}, {}, {"step_by_step": True},
    )

    def _heard(self, stack: ImageStack, options: dict) -> tuple[list, list]:
        """The bar's course, and how many measurements there were at each word of it."""
        measured, told, at = [], [], []
        real = processing.measured_shift

        def counted(*args, **kwargs):
            measured.append(1)
            return real(*args, **kwargs)

        def progress(done: int, total: int) -> None:
            told.append(done / total)
            at.append(len(measured))

        # As if nothing were known well enough: all layers are checked.
        with mock.patch.object(processing, "measured_shift", counted), mock.patch.object(processing, "_WELL_KNOWN", 0.0), \
                mock.patch.object(drift, "available_worker_count", lambda: 2):
            drift.corrected(stack, progress=progress, **options)
        return told, at + [len(measured)]

    def test_the_bar_moves_and_cancel_is_heard(self) -> None:
        stack = _drifting(24)
        for options in self.WAYS:
            with self.subTest(**options):
                told, at = self._heard(stack, options)
                self.assertEqual(told, sorted(told))
                self.assertEqual(told[-1], 1.0)
                # A layer (in up to five regions) for each of two threads, and those they
                # went on to: in the check, of which more layers wait than threads work.
                regions = 1 if options.get("region") or options.get("method") else 5
                self.assertLessEqual(max(np.diff(at[-40:])), 6 * regions)
                self.assertEqual(told.count(1.0), 1)

    def test_what_is_worked_out_of_the_reference_serves_all_layers(self) -> None:
        stack = _drifting(24)
        prepared = []
        real = processing.prepare_correlation_reference

        def counted(image, roi=None):
            prepared.append(1)
            return real(image, roi)

        for method in ("registration", "feature"):
            with self.subTest(method), mock.patch.object(processing, "prepare_correlation_reference", counted):
                prepared.clear()
                drift.corrected(stack, method=method)
                self.assertLess(len(prepared), 5)

    def test_the_result_does_not_depend_on_the_threads(self) -> None:
        stack = _drifting(12)
        stack.data[5] = 1000.0  # nothing to measure by in this one
        for options in ({}, {"step_by_step": True, "region": "all"}, {"method": "registration", "step_by_step": True}):
            with self.subTest(**options), mock.patch.object(processing, "_WELL_KNOWN", 0.0):
                many = drift.corrected(stack, **options)
                with mock.patch.object(drift, "available_worker_count", lambda: 1):
                    one = drift.corrected(stack, **options)
                np.testing.assert_allclose(many.shifts, one.shifts, atol=1e-9)
                self.assertEqual(many.models, one.models)

    def test_regions_in_a_large_image_are_checked_by_all_threads(self) -> None:
        """The check looks at the whole image, too: with three threads, as for the
        regions alone, it took longer in 2048 pixels than one task for each base did."""
        stack = _drifting(4, side=512)
        asked = []
        real = processing._pairs_measured

        def counted(measured_on, wanted, workers, shape, left):
            asked.append(workers)
            return real(measured_on, wanted, workers, shape, left)

        with mock.patch.object(processing, "_pairs_measured", counted), mock.patch.object(processing, "_WELL_KNOWN", 0.0):
            processing.align_stack_multi_roi_translation(
                stack.data, [(16, 16, 120, 120), (300, 40, 120, 120), (60, 320, 120, 120)], num_workers=8
            )
            processing.align_stack_multi_roi_translation(
                stack.data[:, :300, :300], [(16, 16, 120, 120), (150, 150, 120, 120)], num_workers=8
            )
        self.assertEqual(asked, [8, 3])

    def test_measurements_side_by_side(self) -> None:
        """Each once, in the order asked for, but those of a base that shows nothing."""
        bases, asked, left = [], [], []

        def measured_on(base: int):
            bases.append(base)
            if base == 7:
                raise ValueError("one value")

            def measured(index: int):
                asked.append((base, index))
                if index == 3:
                    raise ValueError("noise")
                return base, index

            return measured

        wanted = {0: [1, 2, 3, 4, 5], 7: [8, 9], 2: [3], 4: [5, 6]}
        for workers in (1, 3):
            bases.clear(), asked.clear(), left.clear()
            found = processing._pairs_measured(measured_on, wanted, workers, (64, 64), lambda count, _found: left.append(count))
            self.assertEqual(list(found), [(0, 1), (0, 2), (0, 4), (0, 5), (4, 5), (4, 6)])
            self.assertTrue(all(pair == one for pair, one in found.items()))
            self.assertEqual(sorted(asked), sorted((base, one) for base in (0, 2, 4) for one in wanted[base]))
            self.assertEqual(sorted(bases), [0, 2, 4, 7])
            self.assertEqual((left[0], left[-1], left), (10, 0, sorted(left, reverse=True)))


class MemoryTests(unittest.TestCase):
    def test_no_more_threads_than_fit_into_the_free_memory(self) -> None:
        image = 2048 * 2048 * 8 * processing.COPIES_TO_MEASURE
        for free, threads in ((None, 14), (100 * image, 14), (7 * image, 3), (image, 1), (0, 1)):
            with mock.patch.object(processing, "free_memory", lambda free=free: free):
                self.assertEqual(processing.threads_that_fit(14, (2048, 2048)), threads)
                with processing.side_by_side(14, (2048, 2048)) as pool:
                    self.assertEqual(pool._max_workers, threads)
        with mock.patch.object(processing, "free_memory", lambda: 7 * image):
            self.assertEqual(processing.threads_that_fit(14, (512, 512)), 14)

    def test_the_result_does_not_depend_on_it(self) -> None:
        stack = _drifting(9)
        for options in ({}, {"region": "all"}, {"reference": _drifting(1, sign=-1)}):
            many = drift.corrected(stack, **options)
            with mock.patch.object(processing, "free_memory", lambda: 0):
                one = drift.corrected(stack, **options)
            np.testing.assert_array_equal(many.stack.data, one.stack.data)
            np.testing.assert_array_equal(many.shifts, one.shifts)

    def test_the_matrix_library_has_one_thread_for_each_of_ours(self) -> None:
        """On Windows and Linux they waited for each other, for minutes."""
        seen = []
        real = processing.measured_shift

        def looked_at(*args, **options):
            seen.extend(one["num_threads"] for one in threadpool_info() if one["user_api"] == "blas")
            return real(*args, **options)

        before = [one["num_threads"] for one in threadpool_info() if one["user_api"] == "blas"]
        with mock.patch.object(processing, "measured_shift", looked_at):
            for step_by_step in (False, True):
                for region in ("all", None):
                    drift.corrected(_drifting(4), region=region, step_by_step=step_by_step)
        self.assertLessEqual(set(seen), {1})  # (none at all with the Mac's own library)
        self.assertEqual([one["num_threads"] for one in threadpool_info() if one["user_api"] == "blas"], before)

    def test_the_limit_reaches_the_library_of_numpy(self) -> None:
        """numpy 2.6 renamed it on Windows: the limit passed over it, and a
        drift correction took a minute and more instead of two seconds."""
        packages = Path(np.__file__).parent.parent
        own = {path.name.lower() for path in packages.glob("numpy.libs/*openblas*")}  # (none on the Mac)
        with one_matrix_thread():
            reached = {Path(one["filepath"]).name.lower(): one["num_threads"] for one in threadpool_info()}
        self.assertEqual({name: reached.get(name) for name in own}, dict.fromkeys(own, 1))

    def test_a_layer_corrected_is_kept_once(self) -> None:
        """With several regions each layer also stayed in memory beside the result."""
        kept = []

        def looked_at(futures):
            kept.extend(futures)
            return as_completed(futures)

        with mock.patch.object(processing, "as_completed", looked_at):
            drift.corrected(_drifting(8))
        self.assertEqual(len(kept), 7)
        self.assertLess(max(np.size(part) for future in kept for part in future.result()), 100)


    def test_the_console_corrects_a_wave_without_a_copy_of_it(self) -> None:
        experiment = Experiment()
        item = experiment.add_stack(_drifting(5))
        before = item.stack.data.copy()
        console = WaveConsole(PyAthinaSession(experiment))
        wave = console._wave_for(item)
        stack = console._stack_of(wave, only_read=True)
        self.assertTrue(np.may_share_memory(stack.data, wave._own().values))
        self.assertFalse(stack.data.flags.writeable)
        self.assertTrue(wave._own().values.flags.writeable)
        stack.data_array.attrs["changed"] = 1
        self.assertNotIn("changed", wave._own().attrs)

        given = []
        real = drift.corrected

        def looked_at(stack, **options):
            given.append(stack.data)
            return real(stack, **options)

        with mock.patch.object(drift, "corrected", looked_at), redirect_stdout(StringIO()):
            console.push("made = Drift(s)")
        self.assertFalse(given[0].flags.writeable)
        made = next(one for one in experiment.items() if one.name == "made")
        self.assertFalse(np.may_share_memory(made.stack.data, given[0]))
        self.assertTrue(made.stack.data.flags.writeable)
        np.testing.assert_array_equal(item.stack.data, before)
        self.assertNotIn("alignment_shifts", item.stack.data_array.attrs)


class LimitTests(unittest.TestCase):
    def test_the_words_for_the_limit_are_true(self) -> None:
        self.assertEqual(drift.implausible_limit_text((1024, 1024)), "a tenth of the image, 102 px here")
        self.assertEqual(drift.implausible_limit_text((256, 1024)), "a tenth of the image, 102 px along x and 26 px along y here")
        self.assertEqual(drift.implausible_limit_text((60, 64)), "8 px")
        small = _drifting(3, side=60)
        small.data[2] = np.roll(small.data[2], 12, axis=1)
        with self.assertRaises(drift.DriftTooLarge) as caught:
            drift.corrected(small, region="all")
        self.assertTrue(caught.exception.finding.endswith("(more than 8 px)."), caught.exception.finding)


if __name__ == "__main__":
    unittest.main()
