"""How an image lies, as its history tells (pyathina.image_frame): through
4D data, added images, axes turned round and the console. Each picture is
checked against a lab of its own: an image that shows one corner."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QDialog, QInputDialog, QMessageBox

from pyathina import chunks
from pyathina.console_lines import moves_nothing
from pyathina.domain_polar import DomainPolarDialog
from pyathina.image_frame import Frame, image_fov_rotation, image_frame, reversed_axes, turn_left
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY as HISTORY
from pyathina.image_operations import (
    bin_stack,
    layer_orders,
    normalize_stack_by_image,
    normalize_stack_by_stack,
    resample_stack,
    rotate_image_from_metadata,
    rotate_stack,
)
from pyathina.models import ImageStack
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from pyathina.repeat_processing import run_step
from pyathina.scripting import PyAthinaSession
from pyathina.stitching import layers_side_by_side
from pyathina.xmcd import InteractiveXMCDWindow, calculate_image_expression_stack, calculate_xmcd_stack
from pyathina.xmld_angle import lab_start
from tests.main_window_case import MainWindowTestCase

CAMERA, FLIPPED = Frame(), Frame(flipped=True)
# The lab, with a mark in its top left corner, and the camera's image of it.
LAB = np.zeros((1, 6, 8))
LAB[0, 0, 0] = 1.0
TAKEN = LAB[:, ::-1]


def stack(data, name="s", **attrs) -> ImageStack:
    data = np.asarray(data, dtype=float)
    dims = ("t", "z", "y", "x")[-data.ndim :]
    coords = {dim: np.arange(size, dtype=float) for dim, size in zip(dims, data.shape)}
    return ImageStack.from_xarray(xr.DataArray(data.copy(), dims=dims, coords=coords, attrs=attrs), name=name)


class CommandTests(unittest.TestCase):
    def test_only_plain_console_lines_count_as_harmless(self) -> None:
        for command in (
            "Reverse/DIM=1/P a", "Reverse/P/DIM=0 a", "Reverse a", "ImageRotate/O/A=20 a", "ImageTransform/O flipRows a",
            "MatrixTranspose a", "MatrixOP/O a = b^t", "a[:] = a[:, ::-1]", "a = ndi.rotate(a, 20)", "a = np.rot90(a)",
            "a = a[p][DimSize(a,1)-1-q][r]", "a = b[q][p]", "w = w.T", 'RotateAxes a, "YXZ"', 'a = RotateAxes(a, "YXZ")',
            "a = b(x)(100-y)(z)", "a = b(y)(x)(z)", "a = Interp3D(b, x, 100-y, z)", "a = b[p][idx[q]][r]", "a = mine(a)",
            "a = np.log(np.flip(a, 1))", "a = Smooth(np.flip(a, 1), 3)", "a = _turned * 1", "a = (a + b[q][p][r])/2",
            "a = b x c", "Redimension/E=1/N=(5,5) a", "a = a / 2; a = a.T", "", "for i in range(2): a[i] = a[i].T",
            "a = W('root:raw:b').T", "a = W('root:raw:b')[:, ::-1]", "a = mine(W('root:raw:b'))", "root:raw:a = root:raw:b[q][p]", "a = W(b)",
        ):
            self.assertFalse(moves_nothing(command), command)
        for command in (
            "Reverse/DIM=2 a", "Reverse/DIM=3 a", "Reverse/DIM=1 a", "ImageTransform/O flipPlanes a", "a /= 2",
            "a = b[p][q]*2 - 1", "a = a - dark", 'SetScale/P x, 0, 0.1, "um", a', "Duplicate a, b", "a = a / mon[r]",
            "a = a[p][q][r] / a[p][q][0]", "a = a > 5 ? NaN : a", "a = b(x)(y)[r]", "MatrixFilter/N=3 gauss a",
            "a = Reverse(a)", "a = a[::-1]", "one = a[0]", "a[a > 5] = np.nan", "a = np.where(a > 0, a, np.nan)",
            'a = Smooth(a, 3, "median")', "a = a.astype('float32')", "Concatenate/O {a, b}, c", "Duplicate/O a, b; b *= 2",
            "MatrixOP/O b = (a - c)/(a + c)", "MatrixOP/O b = sumBeams(a)",
            "a = Bin(W('root:raw:b'), 2)", "a = W(\"root:raw:b (1); c\") * 2", "a = W('root:raw:b').copy()", "a = W('root:raw:b')[0]",
            "W('root:raw:a')[:] = 1", "root:raw:a *= 2", "root:raw:a = root:'raw 2':'b (1)' / 2",
        ):
            self.assertTrue(moves_nothing(command), command)


class FrameWindowTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.boxes = []
        for kind in ("information", "warning", "critical"):
            patcher = patch.object(QMessageBox, kind, side_effect=lambda *a, **_k: self.boxes.append(a[2]))
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(QMessageBox, "question", side_effect=self.answer)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.questions = []

    def answer(self, *args, **_kwargs):
        self.questions.append(args[2])
        return QMessageBox.StandardButton.Yes

    def add(self, data, name="s", **attrs):
        return self.window.experiment.get(self.window.add_stack_to_experiment(stack(data, name, **attrs)))

    def front(self, item, chunk=None):
        if chunk is not None:
            self.window.set_item_chunk(item.item_id, chunk)
        self.window.display_experiment_item(item.item_id)
        self.window._set_active_window(item.item_id)
        self.app.processEvents()

    def made(self, action):
        before = {item.item_id for item in self.window.experiment.items()}
        action()
        self.app.processEvents()
        return [
            item for item in self.window.experiment.items() if item.item_id not in before and item.kind != "backup"
        ]

    def select(self, *items):
        return patch.object(
            self.window.workspace, "selected_item_ids", return_value=[item.item_id for item in items]
        )

    def assertLeadsToTheLab(self, item, chunk=None) -> None:
        """The turn the fit's dialog offers brings the mark to its corner."""
        if chunk is not None:
            self.window.set_item_chunk(item.item_id, chunk)
        for layer in lab_start(item.stack).turn.apply(item.stack).data:
            np.testing.assert_allclose(layer, LAB[0], atol=1e-9)

    def turn_one_chunk(self, item, chunk) -> None:
        """Rotate by FoVRot as athina until 1.33 made it when the size stayed
        (FoVRot 0): of the chunk shown only."""
        full = item.full_stack.copy(deep=True)
        full.data_array.values[chunk] = full.data_array.values[chunk][:, ::-1].copy()
        full.data_array.attrs[HISTORY] = [
            {"operation": "rotate_image_from_metadata", "metadata_rotation_degrees": 0.0, "chunks": [chunk]}
        ]
        self.window.experiment.update_stack(item.item_id, full, update_name=False, whole=True)

    # --------------------------------------------------------------- 4D data
    def test_every_chunk_is_turned(self) -> None:
        # With FoVRot 0 or 180, or a flip alone, only the chunk shown was.
        item = self.add(np.stack([np.repeat(TAKEN, 2, axis=0)] * 3), "run", FoVRot=0.0)
        self.front(item, 1)
        self.window.rotate_active_image_from_metadata()
        for image in item.full_stack.data.reshape(-1, *LAB.shape[1:]):
            np.testing.assert_allclose(image, LAB[0], atol=1e-9)
        self.window._overwrite_with_rotation(item.item_id, 180.0, False)
        for image in item.full_stack.data.reshape(-1, *LAB.shape[1:]):
            np.testing.assert_allclose(image, LAB[0, ::-1, ::-1], atol=1e-9)
        for chunk in range(3):
            self.assertLeadsToTheLab(item, chunk)

    def test_a_turn_of_one_chunk_is_that_chunks(self) -> None:
        item = self.add(np.stack([np.repeat(TAKEN, 3, axis=0)] * 3), "run", FoVRot=0.0)
        self.turn_one_chunk(item, 1)
        for chunk, frame in enumerate((CAMERA, FLIPPED, CAMERA)):
            self.window.set_item_chunk(item.item_id, chunk)
            self.assertTrue(image_frame(item.stack).agrees(frame))
            self.assertLeadsToTheLab(item, chunk)
        self.assertIsNone(image_frame(item.full_stack))  # not all alike
        # The chunks taken out, or left, keep how they lay.
        self.front(item, 1)
        with patch.object(QInputDialog, "getText", return_value=("2,1", True)):
            [taken] = self.made(self.window.extract_active_chunks)
        for chunk, frame in enumerate((CAMERA, FLIPPED)):
            self.assertLeadsToTheLab(taken, chunk)
            self.assertTrue(image_frame(taken.stack).agrees(frame))
        for part, frame in zip(self.made(self.window.split_active_chunks_to_folder), (CAMERA, FLIPPED, CAMERA)):
            self.assertTrue(image_frame(part.stack).agrees(frame))
            self.assertLeadsToTheLab(part)
        with patch.object(QInputDialog, "getText", return_value=("0", True)):
            self.window.remove_active_chunks()
        for chunk, frame in enumerate((FLIPPED, CAMERA)):
            self.window.set_item_chunk(item.item_id, chunk)
            self.assertTrue(image_frame(item.stack).agrees(frame))
        # A chunk copied in the console: which one, the history does not say.
        copied = stack(LAB, FoVRot=0.0, **{HISTORY: [
            {"operation": "rotate_image", "angle_degrees_counterclockwise": 0.0, "vertical_flip": True, "chunks": [1]},
            {"operation": "console", "parameters": {"command": "Duplicate/R=[][][][0,0] run, one"}},
        ]})
        self.assertIsNone(image_frame(copied))
        # Averaged, or exchanged with the layers, they are of several chunks.
        [average] = self.made(lambda: self.window.reduce_active_chunks("mean"))
        self.assertIsNone(image_frame(average.stack))
        self.assertIn("not known", lab_start(average.stack).note)
        self.window.swap_active_layers_and_chunks()
        self.assertIsNone(image_frame(item.stack))

    def test_stacks_combined_into_chunks(self) -> None:
        camera = self.add(np.repeat(TAKEN, 2, axis=0), "camera", FoVRot=0.0)
        lab = self.add(np.repeat(TAKEN, 2, axis=0), "lab", FoVRot=0.0)
        self.front(lab)
        self.window.rotate_active_image_from_metadata()
        with patch("pyathina.app_chunks.CombineChunksDialog") as dialog:
            dialog.return_value.exec.return_value = 1
            dialog.return_value.settings.return_value = {
                "name": "four", "start": 0.0, "step": 1.0, "units": "s", "label": "t",
            }
            [four] = self.made(lambda: self.window.combine_stacks_to_4d([camera.item_id, lab.item_id]))
        self.assertLeadsToTheLab(four, 0)
        self.assertLeadsToTheLab(four, 1)
        self.window.set_item_chunk(four.item_id, 1)
        self.assertEqual(image_frame(four.stack), Frame("lab"))
        # A copy made from one chunk lies as that chunk did.
        self.front(four, 1)
        [copy] = self.made(lambda: self.window._save_rotated_copy(four.item_id, 90.0, False))
        self.assertLeadsToTheLab(copy)

    def test_flip_stack_turns_every_chunk_over(self) -> None:
        # They share the z axis: turned over in one chunk only, the layers of
        # the others had the wrong energies (and names).
        values = np.arange(6.0).reshape(3, 2, 1, 1) * np.ones((3, 2, 4, 5))
        run = stack(values, "run").data_array.assign_coords(z=[700.0, 710.0])
        item = self.window.experiment.get(
            self.window.add_stack_to_experiment(ImageStack.from_xarray(run, name="run"))
        )
        self.front(item, 1)
        self.window.flip_active_stack()
        item = self.window.experiment.get(item.item_id)
        np.testing.assert_array_equal(item.full_stack.data, values[:, ::-1])
        np.testing.assert_array_equal(item.full_stack.z_coords, (710.0, 700.0))
        self.assertIn("every chunk of run", self.window.statusBar().currentMessage())

    def test_unpack_to_source_refuses_what_was_4d(self) -> None:
        # It wrote the layers of every chunk over the first stack's images.
        images = [self.add(np.full((1, 4, 5), value), name) for name, value in (("a1", 1.0), ("a2", 2.0), ("b1", 5.0), ("b2", 7.0))]
        pairs = [self.made(lambda two=two: self.window.make_stack_from_selected([i.item_id for i in two]))[0] for two in (images[:2], images[2:])]
        four = chunks.combine_stacks([pair.stack for pair in pairs], name="four", source_names=["first", "second"])
        item = self.window.experiment.get(self.window.add_stack_to_experiment(four))
        self.front(item, 1)
        with patch.object(QInputDialog, "getText", return_value=("0-1", True)):
            [part] = self.made(self.window.extract_active_images)
        self.window._console_window().console.run_igor_line(f"Concatenate/O {{{pairs[0].name}, {pairs[1].name}}}, joined")
        [joined] = [entry for entry in self.window.experiment.items() if entry.name == "joined"]
        self.assertTrue(joined.is_4d)
        for unpacked, chunk in ((item, 1), (part, None), (joined, 1)):
            self.front(unpacked, chunk)
            self.window.unpack_active_stack_to_sources()
            self.assertIn("cannot tell which images the layers", self.boxes[-1])
            self.assertEqual([float(image.stack.data.mean()) for image in images], [1.0, 2.0, 5.0, 7.0])
            # Nor does XMC(L)D name them: these are b1 and b2.
            [result] = self.made(self.window.calculate_selected_xmcd)
            record = result.stack.data_array.attrs[HISTORY][-1]
            self.assertAlmostEqual(float(result.stack.data.mean()), (5.0 - 7.0) / (5.0 + 7.0))
            self.assertEqual(record["w1"]["images"] + record["w2"]["images"], [f"{unpacked.name}[0]", f"{unpacked.name}[1]"])
        # Stacked again, its layers are those of the part, where they go back.
        other = self.add(np.full((1, 4, 5), 9.0), "other")
        [again] = self.made(lambda: self.window.make_stack_from_selected([part.item_id, other.item_id]))
        self.front(again)
        again.stack.data_array.values[:] *= 10.0
        self.window.unpack_active_stack_to_sources()
        means = [float(layer.mean()) for item in (*images, part, other) for layer in self.window.experiment.get(item.item_id).stack.data]
        self.assertEqual(means, [1.0, 2.0, 5.0, 7.0, 50.0, 70.0, 90.0])
        # A stack itself, as Make stack left it, is unpacked.
        pairs[1].stack.data_array.values[:] *= 10.0
        self.front(pairs[1])
        self.window.unpack_active_stack_to_sources()
        self.assertEqual([float(image.stack.data.mean()) for image in images], [1.0, 2.0, 50.0, 70.0])

    def test_layers_go_back_into_their_own_chunk(self) -> None:
        # They went into the chunk shown at that moment, without a backup.
        run = self.add(np.arange(6.0).reshape(3, 2, 1, 1) * np.ones((3, 2, 4, 5)), "run")
        self.front(run, 2)
        other = self.add(np.full((1, 4, 5), 9.0), "other")
        [pile] = self.made(lambda: self.window.make_stack_from_selected([run.item_id, other.item_id]))
        pile.stack.data_array.values[:] += 100.0
        self.front(run, 0)
        self.front(pile)
        self.window.unpack_active_stack_to_sources()
        means = self.window.experiment.get(run.item_id).full_stack.data.mean(axis=(2, 3))
        np.testing.assert_array_equal(means, [[0.0, 1.0], [2.0, 3.0], [104.0, 105.0]])
        self.assertEqual(self.window.experiment.get(run.item_id).stack.data.mean(), 0.5)  # chunk 0 is shown still
        # A stack made before its chunk was recorded: refused.
        for source in pile.stack.data_array.attrs["StackedImageSources"]:
            source.pop("source_chunk", None)
        self.front(pile)
        self.window.unpack_active_stack_to_sources()
        self.assertIn("cannot tell which chunk of 'run'", self.boxes[-1])

    def test_unpack_after_images_were_inserted_into_a_source(self) -> None:
        # The layers went back to the numbers from before the insertion: one
        # place too early, over the inserted image.
        def means(item):
            return self.window.experiment.get(item.item_id).stack.data.mean(axis=(1, 2)).tolist()

        a = self.add(np.arange(1.0, 4.0).reshape(3, 1, 1) * np.ones((3, 4, 5)), "a")
        b, c = self.add(np.full((1, 4, 5), 7.0), "b"), self.add(np.full((1, 4, 5), 9.0), "c")
        self.front(a)
        with self.select(c):
            self.window.insert_selected_images()
        self.assertEqual(means(a), [9.0, 1.0, 2.0, 3.0])
        [pile] = self.made(lambda: self.window.make_stack_from_selected([a.item_id, b.item_id]))
        pile.stack.data_array.values[:] += 100.0
        self.front(pile)
        self.window.unpack_active_stack_to_sources()
        self.assertEqual([means(item) for item in (a, b, c)], [[109.0, 101.0, 102.0, 103.0], [107.0], [9.0]])
        # Its own metadata go on saying which image was put in.
        sources = self.window.experiment.get(a.item_id).stack.data_array.attrs["StackedImageSources"]
        self.assertEqual([source["source_item_id"] for source in sources], [c.item_id, *[a.item_id] * 3])

    def test_what_layer_numbers_mean_is_worked_out_once_for_many_layers(self) -> None:
        # Once a layer, of the whole history: a stack made of 300 layers after
        # 1000 lines in the console took 6 s, and as long to unpack.
        appended = {"operation": "append_images", "insertion_index": 200, "inserted_names": ["Co"]}
        steps = [{"operation": "console", "parameters": {"command": f"run[{line}] = 0"}} for line in range(50)]
        with patch("pyathina.image_operations.json.dumps", wraps=json.dumps) as dumps:
            orders = layer_orders({HISTORY: [*steps, appended]}, range(300))
        self.assertLessEqual(dumps.call_count, 2)
        self.assertEqual(orders, [orders[0]] * 200 + [orders[200]] * 100)
        self.assertNotEqual(orders[0], orders[200])
        self.assertEqual(orders[:1], layer_orders({HISTORY: steps}, [0]))

    def test_unpack_after_a_chunk_was_inserted_into_a_source(self) -> None:
        # The layers put in kept the chunk of the 4D data they came from, which
        # a stack has not: "cannot tell which chunk of 'a'", and nothing unpacked.
        a = self.add(np.arange(1.0, 4.0).reshape(3, 1, 1) * np.ones((3, 4, 5)), "a")
        b = self.add(np.full((1, 4, 5), 7.0), "b")
        run = self.add(np.arange(40.0, 44.0).reshape(2, 2, 1, 1) * np.ones((2, 2, 4, 5)), "run")
        self.front(run, 1)
        self.front(a)
        with self.select(run):
            self.window.insert_selected_images()
        [pile] = self.made(lambda: self.window.make_stack_from_selected([a.item_id, b.item_id]))
        pile.stack.data_array.values[:] += 100.0
        self.front(pile)
        self.window.unpack_active_stack_to_sources()
        self.assertEqual(self.boxes, [])
        experiment = self.window.experiment
        self.assertEqual(experiment.get(a.item_id).stack.data.mean(axis=(1, 2)).tolist(), [142.0, 143.0, 101.0, 102.0, 103.0])
        np.testing.assert_array_equal(experiment.get(run.item_id).full_stack.data.mean(axis=(2, 3)), [[40.0, 41.0], [42.0, 43.0]])

    def test_unpack_refuses_a_source_whose_layers_were_moved_since(self) -> None:
        # They were written over other images, under other energies.
        experiment = self.window.experiment
        values = np.arange(1.0, 4.0).reshape(3, 1, 1) * np.ones((3, 4, 5))
        a, b, c = self.add(values, "a"), self.add(np.full((1, 4, 5), 7.0), "b"), self.add(np.full((1, 4, 5), 9.0), "c")
        [pile] = self.made(lambda: self.window.make_stack_from_selected([a.item_id, b.item_id]))
        pile.stack.data_array.values[:] += 100.0

        def means():
            return experiment.get(a.item_id).stack.data.mean(axis=(1, 2)).tolist()

        def unpacks() -> bool:
            before = means()
            self.front(pile)
            self.window.unpack_active_stack_to_sources()
            if means() != before:
                return True
            self.assertIn("cannot tell where the layers of 'ath_stack' belong in 'a' now", self.boxes[-1])
            return False

        def inserted() -> None:
            with self.select(c):
                self.window.insert_selected_images()

        def removed() -> None:
            with patch.object(QInputDialog, "getText", return_value=("0-0", True)):
                self.window.remove_active_images()

        def console(line: str) -> None:
            self.window._console_window().console.run_igor_line(line)

        untouched = experiment.get(a.item_id).stack.owned_copy()
        for move in (inserted, self.window.flip_active_stack, removed, lambda: console("Reverse/DIM=2 a")):
            experiment.update_stack(a.item_id, untouched.owned_copy(), update_name=False)
            self.front(a)
            move()
            self.assertFalse(unpacks())
        # Stacks of earlier versions do not say how the source was: refused as well.
        for source in pile.stack.data_array.attrs["StackedImageSources"]:
            source.pop("source_order")
        self.assertFalse(unpacks())
        # Images behind the others and other values move nothing.
        experiment.update_stack(a.item_id, untouched.owned_copy(), update_name=False)
        [pile] = self.made(lambda: self.window.make_stack_from_selected([a.item_id, b.item_id]))
        pile.stack.data_array.values[:] += 100.0
        self.front(a)
        with self.select(c):
            self.window.append_selected_images()
        console("a *= 2")
        self.assertTrue(unpacks())
        self.assertEqual(means(), [101.0, 102.0, 103.0, 18.0])

    def test_unpack_refuses_a_source_whose_chunks_were_moved_since(self) -> None:
        run = self.add(np.arange(6.0).reshape(3, 2, 1, 1) * np.ones((3, 2, 4, 5)), "run")
        self.front(run, 1)
        other = self.add(np.full((1, 4, 5), 9.0), "other")
        [pile] = self.made(lambda: self.window.make_stack_from_selected([run.item_id, other.item_id]))
        pile.stack.data_array.values[:] += 100.0
        self.front(run)
        with patch.object(QInputDialog, "getText", return_value=("0", True)):
            self.window.remove_active_chunks()
        self.front(pile)
        self.window.unpack_active_stack_to_sources()
        self.assertIn("belong in 'run' now", self.boxes[-1])
        means = self.window.experiment.get(run.item_id).full_stack.data.mean(axis=(2, 3))
        np.testing.assert_array_equal(means, [[2.0, 3.0], [4.0, 5.0]])
        # Of a stack made now it is known.
        self.front(run, 1)
        [pile] = self.made(lambda: self.window.make_stack_from_selected([run.item_id, other.item_id]))
        pile.stack.data_array.values[:] += 100.0
        self.front(pile)
        self.window.unpack_active_stack_to_sources()
        means = self.window.experiment.get(run.item_id).full_stack.data.mean(axis=(2, 3))
        np.testing.assert_array_equal(means, [[2.0, 3.0], [104.0, 105.0]])

    def test_a_saved_stack_unpacks_into_a_source_turned_over_before(self) -> None:
        a, b = self.add(np.arange(1.0, 4.0).reshape(3, 1, 1) * np.ones((3, 4, 5)), "a"), self.add(np.ones((1, 4, 5)), "b")
        c = self.add(np.full((1, 4, 5), 9.0), "c")
        self.front(a)
        with self.select(c):
            self.window.insert_selected_images()
        self.window.flip_active_stack()
        [pile] = self.made(lambda: self.window.make_stack_from_selected([a.item_id, b.item_id]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "saved.h5"
            save_experiment_hdf5(self.window.experiment, path)
            read = load_experiment_hdf5(path)
        source, stacked = read.get(a.item_id).stack.data_array.attrs, read.get(pile.item_id).stack.data_array.attrs
        for layer, entry in enumerate(stacked["StackedImageSources"][:-1]):
            self.assertEqual((entry["source_item_id"], entry["source_layer"]), (a.item_id, layer))
            self.assertTrue(entry["source_order"])
            self.assertEqual(entry["source_order"], layer_orders(source, [layer])[0])

    def test_every_window_of_a_stack_follows_it(self) -> None:
        # Another window went on showing the old layers: what was extracted or
        # removed there was another image than the one seen.
        def shown(item):
            windows = self.window._stack_displays_for_item(item.item_id)
            self.assertEqual(len(windows), 2)
            return [[float(layer.mean()) for layer in window.stack.data] for window in windows]

        pile = self.add(np.arange(4.0).reshape(4, 1, 1) * np.ones((4, 4, 5)), "pile")
        self.window.experiment.create_backup(pile.item_id)
        self.window.display_experiment_item(pile.item_id)
        self.front(pile)
        self.window.flip_active_stack()
        self.assertEqual(shown(pile), [[3.0, 2.0, 1.0, 0.0]] * 2)
        with patch.object(QInputDialog, "getText", return_value=("1-1", True)):
            self.window.remove_active_images()
        self.assertEqual(shown(pile), [[3.0, 1.0, 0.0]] * 2)
        self.window.restore_experiment_backup(pile.item_id)
        self.assertEqual(shown(pile), [[0.0, 1.0, 2.0, 3.0]] * 2)
        other = self.add(np.full((1, 4, 5), 9.0), "other")
        [again] = self.made(lambda: self.window.make_stack_from_selected([pile.item_id, other.item_id]))
        again.stack.data_array.values[:] += 10.0
        self.front(again)
        self.window.unpack_active_stack_to_sources()
        self.assertEqual(shown(pile), [[10.0, 11.0, 12.0, 13.0]] * 2)

    def test_datasets_whose_axes_run_opposite_ways_are_put_together_as_seen(self) -> None:
        # Their values were joined row by row: the second one mirrored.
        one, two = stack(LAB + 1.0, "one"), stack((LAB + 1.0)[:, ::-1, ::-1] * 2.0, "two")
        array = two.data_array.assign_coords(x=two.x_coords[::-1].copy(), y=two.y_coords[::-1].copy())
        two = ImageStack.from_xarray(array, name="two")  # shown, it is twice the first
        a, b = (self.window.experiment.get(self.window.add_stack_to_experiment(entry)) for entry in (one, two))
        [pile] = self.made(lambda: self.window.make_stack_from_selected([a.item_id, b.item_id]))
        np.testing.assert_array_equal(pile.stack.data[1], 2.0 * pile.stack.data[0])
        four = chunks.combine_stacks([one, two], name="four")
        np.testing.assert_array_equal(four.data[1], 2.0 * four.data[0])
        np.testing.assert_allclose(calculate_xmcd_stack(one, two).data, (1.0 - 2.0) / (1.0 + 2.0))
        np.testing.assert_allclose(calculate_image_expression_stack(one, two, expression="w2/w1").data, 2.0)
        window = InteractiveXMCDWindow(one, two, w1_name="one", w2_name="two")
        np.testing.assert_allclose(window._result.data, -1.0 / 3.0)
        window.close()
        self.front(a)
        with self.select(b):
            self.window.append_selected_images()
        appended = self.window.experiment.get(a.item_id).stack.data
        np.testing.assert_array_equal(appended[1], 2.0 * appended[0])
        # Back into the second one, along its own axes.
        pile.stack.data_array.values[1] *= 10.0
        pile.stack.data_array.attrs["StackedImageSources"][0]["source_layer"] = 0
        self.front(pile)
        self.window.unpack_active_stack_to_sources()
        np.testing.assert_array_equal(self.window.experiment.get(b.item_id).stack.data, 10.0 * two.data)

    def test_a_second_dataset_whose_axes_run_the_other_way_is_compared_as_seen(self) -> None:
        # Its rows were paired by their number: an image over itself was not 1.
        one = stack(LAB + 1.0, "one")
        array = one.data_array.isel(x=slice(None, None, -1), y=slice(None, None, -1)) * 2.0
        a, b = self.add(LAB + 1.0, "one"), self.add(LAB, "two")
        self.window.experiment.update_stack(b.item_id, ImageStack.from_xarray(array, name="two"), update_name=False)
        self.assertEqual(b.stack.y_coords[0], a.stack.y_coords[-1])
        np.testing.assert_allclose(normalize_stack_by_image(a.stack, b.stack).data, 0.5)
        np.testing.assert_allclose(normalize_stack_by_image(b.stack, a.stack).data, 2.0)
        for layers in (None, 0, (0, 0)):
            np.testing.assert_allclose(normalize_stack_by_stack(a.stack, b.stack, layers=layers).data, 0.5)
        # I₀ from an image: −ln(1/2) everywhere.
        self.front(a)
        panel = self.window.processing
        panel.cmb_stxm_i0.setCurrentIndex(panel.cmb_stxm_i0.findData("dataset"))
        panel._fill_stxm_datasets()
        panel.cmb_stxm_i0_dataset.setCurrentIndex(panel.cmb_stxm_i0_dataset.findData(b.item_id))
        [density] = self.made(self.window.stxm_optical_density)
        np.testing.assert_allclose(density.stack.data, np.log(2.0), rtol=1e-6)
        # A polar plot with the image's 1 and 2 as degrees, and twice as much
        # as radii.
        # (In degrees by its units: without them values of 1 and 2 are read
        # as radians, as the angle histogram and the arrow map read them.)
        a.stack.data_array.attrs["units"] = "deg"
        def choose(dialog):
            for combo, item in ((dialog.cmb_angle, a), (dialog.cmb_radius, b)):
                combo.setCurrentIndex(combo.findData(item.item_id))
            return QDialog.DialogCode.Accepted

        with patch.object(DomainPolarDialog, "exec", choose):
            self.window.make_domain_polar_plot()
        profile = self.window.domain_polar_windows[-1].profile
        radii = [profile.base_radius[np.argmin(np.abs(profile.base_theta_degrees - angle))] for angle in (1.5, 2.5)]
        np.testing.assert_allclose(radii, [2.0, 4.0])

    def scan(self, z, units="eV", name="scan"):
        """A stack whose layers hold their own energy, above 700 eV."""
        z = np.asarray(z, dtype=float)
        result = stack(z[:, None, None] - 690.0 + np.zeros((z.size, 4, 5)), name)
        result.data_array = result.data_array.assign_coords(z=("z", z, {"units": units}))
        return self.window.experiment.get(
            self.window.add_stack_to_experiment(ImageStack.from_xarray(result.data_array, name=name))
        )

    def test_scans_in_opposite_directions_are_paired_by_energy(self) -> None:
        # One scan up, the other down: their layers were paired by number.
        up, down = self.scan([700, 701, 703]), self.scan([703, 701, 700])
        for one, two in ((up, down), (down, up)):
            ones = np.ones((3, 4, 5))
            np.testing.assert_allclose(calculate_xmcd_stack(one.stack, two.stack).data, 0.0)
            np.testing.assert_allclose(
                calculate_image_expression_stack(one.stack, two.stack, expression="w1/w2").data, ones
            )
            np.testing.assert_allclose(normalize_stack_by_stack(one.stack, two.stack).data, ones)
            four = chunks.combine_stacks([one.stack, two.stack], name="four")
            np.testing.assert_array_equal(four.z_coords, one.stack.z_coords)
            np.testing.assert_array_equal(four.data[0], four.data[1])
            # A reference layer is the one with that number.
            first = two.stack.data[0, 0, 0]
            np.testing.assert_allclose(
                normalize_stack_by_stack(one.stack, two.stack, layers=0).data, one.stack.data / first
            )
        self.front(up)
        panel = self.window.processing
        panel.cmb_stxm_i0.setCurrentIndex(panel.cmb_stxm_i0.findData("dataset"))
        panel._fill_stxm_datasets()
        panel.cmb_stxm_i0_dataset.setCurrentIndex(panel.cmb_stxm_i0_dataset.findData(down.item_id))
        [density] = self.made(self.window.stxm_optical_density)
        np.testing.assert_allclose(density.stack.data, 0.0, atol=1e-7)
        energies = np.array([703.0, 701.0, 700.0])
        curve = self.window.experiment.add_profile(
            xr.DataArray(energies - 690.0, dims="energy", coords={"energy": ("energy", energies, {"units": "eV"})}),
            name="down", kind="z profile",
        )
        column = self.window.experiment.get(self.window.add_stack_to_experiment(
            ImageStack.from_xarray(down.stack.data_array[:, :1, :1], name="column")
        ))
        for line in (curve, column):
            self.front(up)
            with patch.object(self.window, "_selected_single_reference_item", return_value=line):
                [normalised] = self.made(self.window.normalize_active_stack_by_line)
            np.testing.assert_allclose(normalised.stack.data, 1.0)

    def test_energies_measured_twice_do_not_hide_the_direction(self) -> None:
        # The border of two regions, or an energy read back 1 meV lower: the
        # two were paired by number then, 700 eV with 710 eV.
        for z in (
            [700, 702, 704, 706, 706, 707, 708, 710],
            [700, 702, 704, 707, 707.003, 707.002, 708, 710],
            [700, 700, 710, 710],
        ):
            up, down = self.scan(z).stack, self.scan(z[::-1]).stack
            for one, two in ((up, down), (down, up)):
                near = {"rtol": 0.0, "atol": 2e-4}  # (images at one energy keep their order: 2 meV of 17 eV above 690)
                np.testing.assert_allclose(calculate_xmcd_stack(one, two).data, 0.0, **near)
                np.testing.assert_allclose(normalize_stack_by_stack(one, two).data, 1.0, **near)
                four = chunks.combine_stacks([one, two], name="four")
                np.testing.assert_allclose(four.data[0], four.data[1], rtol=2e-4)
                for here, there in layers_side_by_side([one, two]):
                    self.assertAlmostEqual(one.z_coords[here], two.z_coords[there], delta=0.0021)  # (2 meV)
        # Another energy at one layer, but the other way: not 700 with 703 eV.
        two = calculate_image_expression_stack(self.scan([700, 701, 703]).stack, self.scan([703, 701, 701]).stack, expression="w2")
        np.testing.assert_allclose(two.data[:, 0, 0], [11.0, 11.0, 13.0])
        # A loop stays as it is, and so does one energy read back again and again.
        for one, two in (
            ([700, 705, 710, 705, 700.5], [710, 705, 700, 705, 710.5]),
            ([707.0, 707.001, 707.001], [707.001, 707.001, 707.0]),
            ([707.001, 707.0], [707.0, 707.001]),
        ):
            one, two = self.scan(one).stack, self.scan(two).stack
            result = calculate_image_expression_stack(one, two, expression="w2")
            np.testing.assert_allclose(result.data, two.data)
        # One energy read back beside a scan: by number in both orders.
        one, two = self.scan([707.0, 707.001, 707.002]).stack, self.scan([709.0, 708.0, 707.0]).stack
        for w1, w2 in ((one, two), (two, one)):
            np.testing.assert_array_equal(calculate_image_expression_stack(w1, w2, expression="w2").data, w2.data)

    def test_kinetic_and_binding_energies_of_one_scan_are_not_turned_round(self) -> None:
        # Of the same numbers, at a photon energy twice the kinetic energy:
        # 97 eV of kinetic energy was put together with 97 eV of binding energy.
        kinetic = np.arange(94.0, 107.0)
        values = np.exp(-0.5 * (kinetic - 97.0) ** 2)[:, None, None] + np.ones((13, 4, 5))

        def over(energies, name):
            z = xr.DataArray(energies, dims="z", attrs={"units": "eV", "long_name": name})
            return ImageStack.from_xarray(stack(values).data_array.assign_coords(z=z), name=name)

        measured = over(kinetic, "Kinetic energy")
        one, two = measured, over(200.0 - kinetic, "Binding energy")
        for w1, w2 in ((one, two), (two, one)):
            np.testing.assert_allclose(calculate_xmcd_stack(w1, w2).data, 0.0)
            np.testing.assert_allclose(normalize_stack_by_stack(w1, w2).data, 1.0)
        back = over(kinetic[::-1], "Kinetic energy")
        np.testing.assert_array_equal(back.along(one, layers=True).data, values[::-1])
        # Binned, with a layer left over: the same energy goes from each, over
        # either kind and in either direction (one lay a layer beside the other).
        for photon in (200.0, 700.0):
            two = over(photon - kinetic, "Binding energy")
            down = ImageStack.from_xarray(two.data_array.isel(z=slice(None, None, -1)), name="down")
            one, two, down = (bin_stack(entry, (2, 1, 1), source_name="s") for entry in (measured, two, down))
            for w1, w2 in ((one, two), (two, down)):
                np.testing.assert_allclose(calculate_xmcd_stack(w1, w2).data, 0.0, atol=1e-12)

    def test_a_dataset_stored_the_other_way_is_binned_over_the_same_places(self) -> None:
        # The rows and layers left over went from the stored end: w2 lay one
        # pixel, or one energy, beside w1.
        rng = np.random.default_rng(1)
        w1 = stack(rng.uniform(1.0, 2.0, (5, 7, 9)))
        w1.data_array = w1.data_array.assign_coords(z=("z", 700.0 + np.arange(5.0), {"units": "eV"}))
        for turned in ("y", "x", "z", "zyx"):
            w2 = ImageStack.from_xarray(w1.data_array.isel({axis: slice(None, None, -1) for axis in turned}), name="w2")
            one, two = (bin_stack(entry, (2, 2, 2), source_name="s") for entry in (w1, w2))
            other = two.along(one, layers=True)
            for axis in ("z", "y", "x"):
                np.testing.assert_allclose(other.data_array[axis], one.data_array[axis])
            np.testing.assert_allclose(other.data, one.data)
            np.testing.assert_allclose(calculate_xmcd_stack(one, two).data, 0.0, atol=1e-12)
        self.assertEqual(two.data_array.attrs["BinnedSourceLayers"], [["s[1]", "s[2]"], ["s[3]", "s[4]"]])
        # Layers that are paired by number keep their partners: a stack turned
        # with Flip stack to match the other, one energy read back five times.
        for z, units in ((np.arange(5.0), "index"), (707.0 + 0.001 * np.arange(5.0), "eV")):
            w1.data_array = w1.data_array.assign_coords(z=("z", z, {"units": units}))
            w2 = ImageStack.from_xarray(w1.data_array.assign_coords(z=("z", z[::-1], {"units": units})), name="w2")
            np.testing.assert_allclose(calculate_xmcd_stack(w1, w2).data, 0.0, atol=1e-12)
            one, two = (bin_stack(entry, (2, 1, 1), source_name="s") for entry in (w1, w2))
            np.testing.assert_allclose(calculate_xmcd_stack(one, two).data, 0.0, atol=1e-12)
            self.assertEqual(two.data_array.attrs["BinnedSourceLayers"], [["s[0]", "s[1]"], ["s[2]", "s[3]"]])

    def test_other_layers_are_paired_by_number(self) -> None:
        # Layers that only have numbers: Flip stack turned one to match the
        # other. Also another unit, energies that go up and down again, and
        # energies of another edge.
        up = self.scan([700, 701, 703])
        for one, two in (
            (self.scan([0, 1, 2], "index"), self.scan([2, 1, 0], "index")),
            (self.scan([0, 1, 2], "index"), self.scan([703, 701, 700])),
            (up, self.scan([703, 700, 701])),
            (up, self.scan([700, 701, 703])),
            (up, self.scan([702, 704, 705])),
            (up, self.scan([853, 851, 850])),
        ):
            for result in (
                calculate_image_expression_stack(one.stack, two.stack, expression="w2").data,
                chunks.combine_stacks([one.stack, two.stack], name="four").data[1],
                one.stack.data / normalize_stack_by_stack(one.stack, two.stack).data,
            ):
                np.testing.assert_allclose(result, two.stack.data)
        # An energy measured twice is no turning back: 703 goes with 703.
        two = self.scan([703, 701, 701]).stack
        np.testing.assert_allclose(calculate_image_expression_stack(up.stack, two, expression="w2").data, two.data[[1, 2, 0]])

    def test_a_preview_turned_before_it_is_saved(self) -> None:
        # The steps made on the preview came before its XMC(L)D in the
        # history, and the image was taken for one as the camera took it
        # (2026-12-13).
        plus = self.add(1.0 + TAKEN, "plus", FoVRot=0.0)
        minus = self.add(1.0 - TAKEN, "minus", FoVRot=0.0)
        with patch.object(self.window, "_select_xmcd_sources", return_value=(plus, minus)):
            self.window.open_interactive_xmcd()
        [window] = self.window.interactive_xmcd_windows
        self.window._set_active_window(window.item_id, window)
        with patch.object(QInputDialog, "getItem", return_value=("YXZ", True)):
            self.window.rotate_active_axes()
        # The statistics of w1 are of all its pixels still; an area on the
        # turned preview is another place on w1 and w2.
        self.assertEqual([window.statistics()[name]["count"] for name in ("w1", "w2_scaled", "xmcd")], [TAKEN.size] * 3)
        self.assertAlmostEqual(window.statistics()["w1"]["mean"], 1.0 + TAKEN.mean())
        window.viewer.set_selection_geometry({"type": "rectangle", "bounds": [-0.5, -0.5, 2.0, 3.0]})
        stats = window.statistics()
        self.assertEqual([stats[name]["count"] for name in ("w1", "w2_scaled", "xmcd")], [0, 0, 6])
        window.viewer.remove_area_selection()
        [saved] = self.made(window.save_requested.emit)
        window.close()
        np.testing.assert_array_equal(saved.stack.data, TAKEN.transpose(0, 2, 1))
        attrs = saved.stack.data_array.attrs
        self.assertEqual([record["operation"] for record in attrs[HISTORY]], ["interactive_xmcd", "rotate_axes"])
        self.assertEqual(attrs["ListOfOperations"], ["calculate_xmcd_stack", "rotate_axes"])
        self.assertLeadsToTheLab(saved)

    # ----------------------------------------------------------- other steps
    def test_images_added_to_a_stack(self) -> None:
        for turned in (False, True):
            for added_turned in (False, True):
                pile = self.add(np.repeat(TAKEN, 3, axis=0), f"pile{turned}{added_turned}", FoVRot=0.0)
                one = self.add(TAKEN, f"one{turned}{added_turned}", FoVRot=0.0)
                for item, turn in ((pile, turned), (one, added_turned)):
                    if turn:
                        self.front(item)
                        self.window.rotate_active_image_from_metadata()
                self.front(pile)
                with self.select(one):
                    self.window.append_selected_images()
                pile = self.window.experiment.get(pile.item_id)
                self.assertEqual(pile.stack.n_images, 4)
                self.questions.clear()
                with self.subTest(turned=turned, added_turned=added_turned):
                    if turned == added_turned:
                        self.assertLeadsToTheLab(pile)
                        self.assertFalse(lab_start(pile.stack).warning)
                    else:
                        self.assertIsNone(image_frame(pile.stack))
                        self.assertIn("not known", lab_start(pile.stack).note)
                        # Rotate by FoVRot asks, as it cannot tell.
                        self.window.rotate_active_image_from_metadata()
                        self.assertIn("does not say how its images lie", self.questions[-1])
        # Each turned to the lab by its own FoVRot, they lie alike there.
        pile = self.add(np.repeat(TAKEN, 3, axis=0), "pile of 0", FoVRot=0.0)
        other = self.add(TAKEN, "image of 0.2", FoVRot=0.2)
        for item in (pile, other):
            self.front(item)
            self.window.rotate_active_image_from_metadata()
        other = self.window.experiment.get(other.item_id)
        pile_shape = pile.stack.shape2d
        other.stack = ImageStack.from_xarray(
            other.stack.data_array.isel(y=slice(0, pile_shape[0]), x=slice(0, pile_shape[1])), name=other.name
        )
        self.front(pile)
        with self.select(other):
            self.window.append_selected_images()
        pile = self.window.experiment.get(pile.item_id)
        self.assertEqual(pile.stack.n_images, 4)
        self.assertTrue(lab_start(pile.stack).done)
        # An added image of another FoVRot is told.
        pile = self.add(np.repeat(TAKEN, 3, axis=0), "pile", FoVRot=0.0)
        other = self.add(TAKEN, "other", FoVRot=2.0)
        self.front(pile)
        with self.select(other):
            self.window.insert_selected_images()
        pile = self.window.experiment.get(pile.item_id)
        self.assertEqual(lab_start(pile.stack).note, "The images differ in FoVRot: 0° to 2°.")

    def test_layers_unpacked_lie_as_their_stack_did(self) -> None:
        images = [self.add(TAKEN, f"image{n}", FoVRot=0.0) for n in range(3)]
        [pile] = self.made(lambda: self.window.make_stack_from_selected([i.item_id for i in images]))
        # Turned over by hand, with the size it had, then written back.
        self.front(pile)
        self.window._overwrite_with_rotation(pile.item_id, 0.0, True)
        self.window.unpack_active_stack_to_sources()
        for image in images:
            image = self.window.experiment.get(image.item_id)
            np.testing.assert_allclose(image.stack.data, LAB, atol=1e-9)
            self.assertLeadsToTheLab(image)
            self.assertEqual(turn_left(image.stack), (0.0, False))

    def test_an_axis_turned_round_shows_the_image_mirrored(self) -> None:
        before = stack(TAKEN, FoVRot=0.0)
        for ranges, reversed_ones, frame in (
            ({"x": (0.0, 7.0), "y": (0.0, 5.0)}, [], CAMERA),
            ({"x": (0.0, 70.0), "y": (5.0, 0.0)}, ["y"], FLIPPED),
            ({"x": (7.0, 0.0), "y": (0.0, 5.0)}, ["x"], Frame(flipped=True, turn=180.0)),
            ({"x": (7.0, 0.0), "y": (5.0, 0.0)}, ["x", "y"], Frame(turn=180.0)),
        ):
            item = self.add(TAKEN, "scaled", FoVRot=0.0)
            with patch("pyathina.app_scaling.DatasetScalingDialog") as dialog:
                dialog.return_value.exec.return_value = 1
                names = ("x", "y", "z")
                dialog.return_value.scaling.return_value = (
                    {**ranges, "z": (0.0, 0.0)}, dict.fromkeys(names, ""), dict.fromkeys(names, ""),
                )
                self.window.set_item_scaling(item.item_id)
            scaled = self.window.experiment.get(item.item_id).stack
            with self.subTest(ranges=ranges):
                self.assertEqual(reversed_axes(before, scaled), reversed_ones)
                self.assertTrue(image_frame(scaled).agrees(frame))
                # As the window shows it, the turn offered leads to the lab.
                lab = lab_start(scaled).turn.apply(scaled)
                shown = lab.data[0]
                shown = shown[::-1] if lab.y_coords[0] > lab.y_coords[-1] else shown
                shown = shown[:, ::-1] if lab.x_coords[0] > lab.x_coords[-1] else shown
                np.testing.assert_allclose(shown, LAB[0], atol=1e-9)
        # Of 1.33, whose record does not say which way the axes ran before.
        old = stack(TAKEN, FoVRot=0.0, **{HISTORY: [{"operation": "set_dataset_scaling", "axis_ranges": {"x": (7.0, 0.0), "y": (0.0, 5.0)}}]})
        self.assertIsNone(image_frame(old))
        old.data_array.attrs[HISTORY][0]["axis_ranges"]["x"] = (0.0, 7.0)
        self.assertEqual(image_frame(old), CAMERA)

    def test_what_loses_the_images_metadata_keeps_how_they_lie(self) -> None:
        # Binned or resampled along the layers, or processed by Spectral PCA,
        # a stack in the lab counted as the camera's images: turned again.
        def binned(item):
            return ImageStack.from_xarray(bin_stack(item.stack, (2, 1, 1), source_name="s").data_array, name="binned")

        def resampled(item):
            return resample_stack(item.stack, (3, *item.stack.shape2d), source_name="s")

        for turned in (False, True):
            images = [self.add(TAKEN * (n + 1), f"{n}{turned}", FoVRot=0.0) for n in range(4)]
            if turned:
                for image in images:
                    self.front(image)
                    self.window.rotate_active_image_from_metadata()
            [pile] = self.made(lambda images=images: self.window.make_stack_from_selected([i.item_id for i in images]))
            for make in (binned, resampled):
                result = make(pile)
                self.window._record_image_operation(result, pile, "image_binning", function_name="bin_stack")
                start = lab_start(result)
                with self.subTest(make=make.__name__, turned=turned):
                    self.assertEqual((start.done, start.warning), (turned, False))
                    self.assertEqual(start.turn.flip_y, not turned)
                    self.assertEqual(image_fov_rotation(result), 0.0)
            self.front(pile)
            self.window.open_spectral_pca()
            source = self.window.spectral_pca_windows[-1].source_metadata
            self.window.spectral_pca_windows[-1].close()
            for kept in (source, {"snapshot_attrs": source["snapshot_attrs"]}):  # as 1.33 kept it
                start = lab_start(stack(pile.stack.data, "reconstruction", pyathina_analysis={"source": kept}))
                self.assertEqual((start.done, start.warning), (turned, False))
        # Spectral PCA of one chunk: it lies as that chunk does.
        run = self.add(np.stack([np.repeat(TAKEN, 3, axis=0)] * 2), "run", FoVRot=0.0)
        self.turn_one_chunk(run, 1)
        for chunk, turned in enumerate((False, True)):
            self.front(run, chunk)
            self.window.open_spectral_pca()
            source = self.window.spectral_pca_windows[-1].source_metadata
            self.window.spectral_pca_windows[-1].close()
            start = lab_start(stack(run.stack.data, "reconstruction", pyathina_analysis={"source": source}))
            self.assertEqual((start.done, start.warning), (turned, False))
        # A console command that leaves another number of layers.
        item = self.add(np.repeat(TAKEN, 4, axis=0), "four", FoVRot=0.0)
        self.front(item)
        self.window.rotate_active_image_from_metadata()
        self.window._console_window().console.run_igor_line("Redimension/N=(-1,-1,3) four")
        self.assertTrue(lab_start(self.window.experiment.get(item.item_id).stack).done)

    def test_the_fovrot_of_each_image_stays_with_it(self) -> None:
        # One image of another FoVRot added to a folder's stack left only its.
        folder = [{"FoVRot": 25.0} for _ in range(6)]
        pile = self.add(np.repeat(TAKEN, 6, axis=0), "folder", elmitec_image_metadata=folder)
        self.front(pile)
        with self.select(self.add(TAKEN, "other", FoVRot=31.0)):
            self.window.append_selected_images()
        start = lab_start(self.window.experiment.get(pile.item_id).stack)
        self.assertEqual((start.turn.fov_rotation, start.warning), (25.0, True))
        self.assertEqual(start.note, "The images differ in FoVRot: 25° to 31°.")
        # It goes again: nothing to say of it.
        with patch.object(QInputDialog, "getText", return_value=("6-6", True)):
            self.window.remove_active_images()
        start = lab_start(self.window.experiment.get(pile.item_id).stack)
        self.assertEqual((start.turn.fov_rotation, start.note), (25.0, "FoVRot from the metadata."))
        # One without any: not known of every image.
        with self.select(self.add(TAKEN, "none")):
            self.window.append_selected_images()
        stacked = self.window.experiment.get(pile.item_id).stack
        self.assertEqual(lab_start(stacked).note, "FoVRot is not known of every image: check it.")
        with self.assertRaisesRegex(ValueError, "not known of every image"):
            rotate_image_from_metadata(stacked)

    def test_each_chunk_has_the_fovrot_of_the_stack_it_was(self) -> None:
        taken = {0.0: TAKEN, 180.0: TAKEN[:, ::-1, ::-1]}
        items = [self.add(np.repeat(image, 2, axis=0), f"at {value:g}", FoVRot=value) for value, image in taken.items()]
        with patch("pyathina.app_chunks.CombineChunksDialog") as dialog:
            dialog.return_value.exec.return_value = 1
            dialog.return_value.settings.return_value = {"name": "two", "start": 0.0, "step": 1.0, "units": "", "label": "t"}
            [two] = self.made(lambda: self.window.combine_stacks_to_4d([item.item_id for item in items]))
        for chunk, value in enumerate(taken):
            self.window.set_item_chunk(two.item_id, chunk)
            self.assertEqual(image_fov_rotation(two.stack), value)
            self.assertFalse(lab_start(two.stack).warning)
            self.assertLeadsToTheLab(two, chunk)
        # Rotate by FoVRot turned every chunk by the first's, "to the lab".
        self.front(two, 1)
        before = two.full_stack.data.copy()
        self.window.rotate_active_image_from_metadata()
        self.assertIn("different FoV rotation values", self.boxes[-1])
        np.testing.assert_array_equal(self.window.experiment.get(two.item_id).full_stack.data, before)
        with self.assertRaisesRegex(ValueError, "different FoV rotation values"):
            run_step(two.full_stack, {"operation": "rotate_image_from_metadata"})

    def test_a_console_step_is_followed_or_not_known(self) -> None:
        def shown(stack) -> np.ndarray:
            image = stack.data[0]
            image = image[::-1] if stack.y_coords[0] > stack.y_coords[-1] else image
            return image[:, ::-1] if stack.x_coords[0] > stack.x_coords[-1] else image

        console = self.window._console_window().console
        for mode, lines, known in (
            ("igor", ['RotateAxes cam, "YXZ"'], False),
            ("igor", ["Reverse/DIM=1 cam"], True),
            ("igor", ["Reverse/DIM=1 cam", 'SetScale/I y, 0, 5, "um", cam'], True),  # it shows mirrored since
            ("igor", ['SetScale/I x, 7, 0, "um", cam'], True),
            ("igor", ["Duplicate/O cam, o", "cam = o(x)(5-y)(z)"], False),
            ("igor", ["Duplicate/O cam, o", "Reverse/DIM=1 o", "cam = o"], False),
            ("igor", ["Duplicate/O cam, o", "ImageTransform/O flipCols o", "cam = o"], False),
            ("igor", ["Duplicate/O cam, o; cam = o / 2"], True),
            ("python", ["cam = np.flip(cam, 1)"], False),
            ("python", ["cam = cam * 2"], True),
            ("python", ["cam = Reverse(cam)"], True),
        ):
            for item in self.window.experiment.items():
                self.window.experiment.remove(item.item_id)
            self.add(np.repeat(TAKEN, 2, axis=0), "cam", FoVRot=0.0)
            console.set_mode(mode)
            for line in lines:
                console.push(line)
            [cam] = [item for item in self.window.experiment.items() if item.name == "cam"]
            start = lab_start(cam.stack)
            with self.subTest(lines=lines):
                self.assertEqual(image_frame(cam.stack) is not None, known)
                self.assertEqual(start.warning, not known)
                if known:
                    lab = shown(start.turn.apply(cam.stack))
                    np.testing.assert_allclose(lab / lab.max(), LAB[0], atol=1e-9)
                else:
                    self.assertEqual(start.note, "How the images lie is not known: check the turn.")
                    self.assertTrue(start.turn.flip_y)  # as if it had not turned them
        # A stack in the lab stays what is offered for it after such a line.
        item = self.add(TAKEN, "lab", FoVRot=0.0)
        self.front(item)
        self.window.rotate_active_image_from_metadata()
        console.push("lab = np.array(lab)")
        start = lab_start(self.window.experiment.get(item.item_id).stack)
        self.assertEqual((start.turn.needed, start.warning), (False, True))
        # Scripts: athina's own operations are followed, whatever the spelling.
        session = PyAthinaSession(self.window.experiment)
        turned = session.apply("rotate-axes", self.add(TAKEN, "one", FoVRot=0.0), permutation="YXZ")
        self.assertLeadsToTheLab(turned)
        added = session.add(turned.stack, name="mine", sources=[turned])
        self.assertIsNone(image_frame(added.stack))

    def test_a_chunk_taken_in_the_console(self) -> None:
        # Which chunk quad[1] is, the history does not say: known only when
        # all lie alike.
        console = self.window._console_window().console
        console.set_mode("python")
        for name, turn in (("alike", False), ("unlike", True)):
            item = self.add(np.stack([np.repeat(TAKEN, 2, axis=0)] * 2), name, FoVRot=0.0)
            if turn:
                self.turn_one_chunk(item, 1)
            console.push(f"one = {name}[1]")
            [one] = [entry for entry in self.window.experiment.items() if entry.name == "one"]
            self.assertEqual(image_frame(one.stack) is None, turn)

    def test_a_turn_of_133_with_one_axis_backwards_went_the_other_way(self) -> None:
        steps = {"x": -1.0, "y": 1.0}
        turn = {"operation": "rotate_image_from_metadata", "metadata_rotation_degrees": 25.0, "source_axis_steps": steps}
        by_hand = {"operation": "rotate_image", "angle_degrees_counterclockwise": 25.0, "vertical_flip": True}
        image = stack(TAKEN, FoVRot=25.0).data_array
        image = image.assign_coords(x=image.x.values[::-1].copy())
        for record in (turn, by_hand):
            for marked in (False, True):  # the turns recorded since say which way they went
                history = [{**record, **({"turned_as_seen": True} if marked else {})}]
                start = lab_start(ImageStack.from_xarray(image.assign_attrs({HISTORY: history}), name="s"))
                with self.subTest(operation=record["operation"], marked=marked):
                    self.assertEqual(start.done, marked)
                    self.assertEqual(start.turn.fov_rotation, 0.0 if marked else 50.0)
                    self.assertFalse(start.turn.flip_y)
        both = stack(TAKEN, FoVRot=25.0, **{HISTORY: [{**turn, "source_axis_steps": {"x": -1.0, "y": -1.0}}]})
        self.assertTrue(lab_start(both).done)
        # Every command that turns an image marks its record.
        item = self.add(TAKEN, "new", FoVRot=0.0)
        self.front(item)
        self.window.rotate_active_image_from_metadata()
        self.window._overwrite_with_rotation(item.item_id, 90.0, False)
        records = self.window.experiment.get(item.item_id).stack.data_array.attrs[HISTORY]
        records += [{"operation": record["operation"], **run_step(stack(TAKEN, FoVRot=0.0), record)[1]} for record in (turn, by_hand)]
        self.assertEqual([record["turned_as_seen"] for record in records], [True] * 4)

    def test_rotate_by_fovrot_asks_only_when_it_would_miss_the_lab(self) -> None:
        item = self.add(TAKEN, "one", FoVRot=25.0)
        turns = [{"operation": "rotate_image_from_metadata", "metadata_rotation_degrees": 25.0}]
        for history, asked in (
            ([], ""), (turns, "was turned already"), (turns * 2, ""),
            ([{"operation": "rotate_image", "angle_degrees_counterclockwise": -7.5}], "would miss the lab by 7.5°"),
            ([{"operation": "console", "parameters": {"command": "MatrixTranspose one"}}], "does not say how its images lie"),
        ):
            item.stack.data_array.attrs[HISTORY] = [*history, {"operation": "edges"}]
            self.front(item)
            self.questions.clear()
            with patch.object(self.window, "_per_chunk", side_effect=ValueError("stop here")):
                self.window.rotate_active_image_from_metadata()
            with self.subTest(asked=asked):
                self.assertEqual([asked in question for question in self.questions], [True] if asked else [])


if __name__ == "__main__":
    unittest.main()
