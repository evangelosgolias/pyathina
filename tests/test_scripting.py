from __future__ import annotations

import contextlib
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import tifffile
import xarray as xr

from pyathina import __version__
from pyathina.cli import main as cli_main
from pyathina.experiment import Experiment
from pyathina.io import load_stacks_from_files
from pyathina.models import ImageStack
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from pyathina.scripting import (
    SCRIPT_OPERATION_METADATA_KEY,
    PyAthinaSession,
)
from pyathina.scripting_ui import JupyterKernelController
from pyathina.text_spectra import load_text_spectra


class ScriptingTests(unittest.TestCase):
    def test_apply_creates_derived_dataset_with_provenance(self) -> None:
        experiment = Experiment()
        source = experiment.add_stack(
            ImageStack(
                np.arange(2 * 4 * 6, dtype=float).reshape(2, 4, 6),
                name="source",
            )
        )
        changed = []
        session = PyAthinaSession(
            experiment,
            changed=changed.append,
            interface="test",
        )

        result = session.apply(
            "bin",
            source.item_id,
            name="binned",
            z=1,
            y=2,
            x=3,
        )

        self.assertEqual(result.stack.data.shape, (2, 2, 2))
        self.assertEqual(source.stack.data.shape, (2, 4, 6))
        provenance = result.metadata[SCRIPT_OPERATION_METADATA_KEY]
        self.assertEqual(provenance["operation"], "bin")
        self.assertEqual(provenance["interface"], "test")
        self.assertEqual(provenance["pyathina_version"], __version__)  # it was "0.4-dev"
        self.assertEqual(
            provenance["sources"][0]["item_id"],
            source.item_id,
        )
        self.assertEqual(provenance["parameters"], {"z": 1, "y": 2, "x": 3})
        self.assertEqual(changed, [result])

    def test_a_curve_that_no_file_could_hold_is_refused(self) -> None:
        # One curve over dates kept the whole experiment from being saved.
        session = PyAthinaSession(Experiment())
        values, times = np.array([300.0, 290.0]), np.array(["2026-01-01T10:00", "2026-01-01T10:05"], "M8[ns]")
        curve = session.add(xr.DataArray(values, dims=("t",), coords={"t": [0.0, 300.0]}), name="cooling")
        for bad, said in (
            (xr.DataArray(values, dims=("t",), coords={"t": times}), "dates or times as its axis 't'"),
            (xr.DataArray(times, dims=("t",)), "dates or times as its values"),
            (np.array(["Fe", "Co"]), "text as its values"),
            (np.array([1, None], dtype=object), "something else than numbers"),
        ):
            with self.subTest(said=said):
                with self.assertRaisesRegex(ValueError, said):
                    session.add(bad, name="bad")
                with self.assertRaisesRegex(ValueError, said):
                    session.replace(curve, bad)
        with self.assertRaisesRegex(TypeError, "must be numeric"):  # images too
            session.add(np.zeros((2, 3, 4), "m8[s]"), name="bad")
        self.assertEqual([item.name for item in session.experiment.items()], ["cooling"])
        with tempfile.TemporaryDirectory() as directory:
            session.save(Path(directory) / "exp.h5")

    def test_data_collection_returns_a_defensive_xarray_copy(self) -> None:
        experiment = Experiment()
        item = experiment.add_stack(
            ImageStack(np.zeros((1, 2, 3)), name="source")
        )
        session = PyAthinaSession(experiment)

        data = session.datasets[item.item_id]
        data.data[:] = 10

        np.testing.assert_array_equal(item.stack.data, 0)

    def test_add_accepts_a_one_dimensional_profile(self) -> None:
        session = PyAthinaSession(Experiment())

        item = session.add(
            np.array([1.0, 2.0, 3.0]),
            name="script profile",
        )

        self.assertIsNone(item.stack)
        self.assertEqual(item.profile.dims, ("index",))
        self.assertEqual(
            item.profile.attrs[SCRIPT_OPERATION_METADATA_KEY]["operation"],
            "session.add",
        )

    def test_cli_new_import_and_apply(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "experiment.h5"
            source = root / "source.npy"
            np.save(source, np.arange(24).reshape(1, 4, 6))

            with redirect_stdout(StringIO()):
                self.assertEqual(cli_main(["new", str(project)]), 0)
                self.assertEqual(
                    cli_main(
                        [
                            "import",
                            str(project),
                            str(source),
                            "--name",
                            "source",
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    cli_main(
                        [
                            "apply",
                            str(project),
                            "bin",
                            "source",
                            "--name",
                            "binned",
                            "--param",
                            "z=1",
                            "--param",
                            "y=2",
                            "--param",
                            "x=3",
                        ]
                    ),
                    0,
                )

            restored = load_experiment_hdf5(project)
            self.assertEqual(len(restored), 2)
            result = next(
                item for item in restored.items() if item.name == "binned"
            )
            self.assertEqual(result.stack.data.shape, (1, 2, 2))

    def test_cli_says_what_is_wrong_without_a_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "experiment.h5"
            source = root / "image.npy"
            np.save(source, np.zeros((1, 4, 6)))

            def run(*arguments: str) -> tuple[int, str]:
                errors = StringIO()
                with redirect_stdout(StringIO()), redirect_stderr(errors):
                    code = cli_main(list(arguments))
                return code, errors.getvalue()

            self.assertEqual(run("new", str(project)), (0, ""))
            self.assertEqual(run("import", str(project), str(source)), (0, ""))
            # An imported file keeps its name, extension included.
            self.assertEqual(run("info", str(project), "image.npy"), (0, ""))
            # "new" emptied an experiment, or any file, that was there.
            code, error = run("new", str(project))
            self.assertEqual(code, 1)
            self.assertIn("experiment.h5 exists already", error)
            self.assertEqual(run("info", str(project), "image.npy"), (0, ""))
            self.assertEqual(
                run("info", str(project), "image"),
                (1, "pyathina cli: error: No dataset matches 'image'.\n"),
            )
            code, error = run("list", str(root / "missing.h5"))
            self.assertEqual(code, 1)
            self.assertIn("There is no experiment", error)
            code, error = run(
                "apply", str(project), "bin", "image.npy", "--param", "Z=2"
            )
            self.assertEqual(code, 1)
            self.assertIn("bin does not take Z", error)
            code, error = run("import", str(project), str(root / "missing.npy"))
            self.assertEqual(code, 1)
            self.assertIn("missing.npy", error)
            self.assertNotIn("Traceback", error)
            self.assertEqual(len(load_experiment_hdf5(project)), 1)

    def test_apply_refuses_a_parameter_the_operation_does_not_take(self) -> None:
        # A misspelt parameter used to leave the operation at its default.
        experiment = Experiment()
        experiment.add_stack(ImageStack(np.zeros((2, 4, 6)), name="source"))
        session = PyAthinaSession(experiment)

        with self.assertRaisesRegex(
            ValueError, r"^bin does not take Z \(its parameters: factors, z, y, x\)\.$"
        ):
            session.apply("bin", "source", Z=2)
        with self.assertRaisesRegex(ValueError, r"^average takes no parameters \(z given\)\.$"):
            session.apply("average", "source", z=2)
        with self.assertRaisesRegex(ValueError, r"^rotate_axes needs permutation\.$"):
            session.apply("rotate_axes", "source")
        # filter and edges take what the functions they call take.
        with self.assertRaisesRegex(ValueError, r"^filter does not take radius "):
            session.apply(
                "filter", "source", method="median", size=3, passes=1, radius=2
            )
        with self.assertRaisesRegex(ValueError, r"^filter needs method, size, passes\.$"):
            session.apply("filter", "source")
        with self.assertRaisesRegex(ValueError, r"^edges needs method\.$"):
            session.apply("edges", "source", size=3)
        self.assertEqual(len(experiment), 1)  # nothing was added

        session.apply("bin", "source", z=1, y=2, x=2)
        session.apply("filter", "source", method="median", size=3, passes=1)
        session.apply("Remove-Layers", "source", indices=[0])
        self.assertEqual(len(experiment), 4)

    def test_layers_are_numbers_not_true_and_false(self) -> None:
        # energy > 706 was read as the layers 1 and 0: remove_layers kept
        # those that were to go.
        experiment = Experiment()
        experiment.add_stack(ImageStack(np.arange(4 * 2 * 2.0).reshape(4, 2, 2), name="source"))
        session = PyAthinaSession(experiment)
        mask = np.array([700.0, 705.0, 710.0, 715.0]) > 706
        for operation in ("select_layers", "remove_layers"):
            for given in (mask, list(mask), mask.tolist()):
                with self.assertRaisesRegex(ValueError, r"True and False: np\.flatnonzero"):
                    session.apply(operation, "source", indices=given)
            # (xarray's True and False, of an axis of the dataset, are no bool one by one.)
            energy = xr.DataArray([700.0, 705.0, 710.0, 715.0], dims="z")
            for given in (energy > 706, list(energy > 706), [np.array(False), np.array(True)]):
                with self.assertRaisesRegex(ValueError, r"True and False: np\.flatnonzero"):
                    session.apply(operation, "source", indices=given)
            with self.assertRaisesRegex(ValueError, r"must be a whole number, not 2\.9\.$"):
                session.apply(operation, "source", indices=[2.9])
        self.assertEqual(len(experiment), 1)
        kept = session.apply("select_layers", "source", indices=np.flatnonzero(mask))
        np.testing.assert_array_equal(kept.stack.data[:, 0, 0], [8.0, 12.0])
        kept = session.apply("select_layers", "source", indices=xr.DataArray([3, 0], dims="z"))
        np.testing.assert_array_equal(kept.stack.data[:, 0, 0], [12.0, 0.0])

    def test_apply_refuses_fractions_of_pixels_and_a_parameter_given_twice(self) -> None:
        # bin x=1.9 made a dataset "source [bin]" that was not binned.
        experiment = Experiment()
        experiment.add_stack(ImageStack(np.zeros((2, 4, 6)), name="source"))
        session = PyAthinaSession(experiment)
        for operation, given in (
            ("bin", {"x": 1.9}), ("bin", {"factors": (1, 2.5, 2)}), ("bin", {"x": True}),
            ("crop", {"roi": (0.9, 0, 2, 2)}), ("resample", {"shape": (2, 2.5, 3)}),
        ):
            with self.subTest(operation, **given), self.assertRaisesRegex(ValueError, "must be a whole number, not "):
                session.apply(operation, "source", **given)
        for operation, given in (
            ("bin", {"factors": (1, 2, 2), "z": 2}), ("crop", {"roi": (0, 0, 2, 2), "roi_pixel": (0, 0, 1, 1)}),
            ("resample", {"shape": (2, 2, 3), "target_shape": (2, 4, 6)}),
        ):
            with self.subTest(operation, **given), self.assertRaisesRegex(ValueError, ", not both"):
                session.apply(operation, "source", **given)
        self.assertEqual(len(experiment), 1)
        self.assertEqual(session.apply("bin", "source", x=2.0).stack.data.shape, (2, 4, 3))
        # What rounding leaves is no fraction: "must be a whole number, not 3."
        self.assertEqual(session.apply("bin", "source", x=0.3 / 0.1).stack.data.shape, (2, 4, 2))
        self.assertEqual(session.apply("crop", "source", roi=(0, 0, 0.1 * 3 * 10, 2)).stack.data.shape, (2, 2, 3))

    def test_replace_keeps_the_values_it_was_given(self) -> None:
        # The dataset went on with the script's own array.
        session = PyAthinaSession(Experiment())
        for shape in ((3, 4), (2, 3, 4), (2, 2, 3, 4)):
            values = np.arange(np.prod(shape), dtype=float).reshape(shape)
            for given in (xr.DataArray(values.copy(), dims=("t", "z", "y", "x")[-len(shape):]), values.copy()):
                with self.subTest(shape=shape, kind=type(given).__name__):
                    item = session.add(np.zeros((1, 2, 2)), name="w")
                    session.replace(item, given)
                    given -= 5
                    np.testing.assert_array_equal(session.get(item).values.reshape(shape), values)

    def test_masked_points_are_nan(self) -> None:
        # A hot pixel that was masked came back.
        session = PyAthinaSession(Experiment())
        image = np.ma.masked_greater(np.array([[1, 2], [3, 60000]], np.uint16), 1000)
        for item in (session.add(image, name="a"), session.replace(session.add(np.ones((2, 2)), name="b"), image)):
            np.testing.assert_array_equal(session.get(item).values[0], [[1.0, 2.0], [3.0, np.nan]])
        for item in (session.add(image[1], name="c"), session.replace(session.add(np.ones(2), name="d"), image[1])):
            np.testing.assert_array_equal(session.get(item).values, [3.0, np.nan])

    def test_cli_writes_over_no_other_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project, other, notes = root / "week2.h5", root / "week1.h5", root / "notes.txt"
            for path, name in ((project, "Fe"), (other, "Co")):
                PyAthinaSession(Experiment()).save(path)
                np.save(root / f"{name}.npy", np.arange(24.0).reshape(1, 4, 6))
                with redirect_stdout(StringIO()):
                    self.assertEqual(cli_main(["import", str(path), str(root / f"{name}.npy"), "--name", name]), 0)
            notes.write_text("my notes")
            command = ["apply", str(project), "bin", "Fe", "--param", "x=2", "--output"]
            for path in (other, notes):
                said = StringIO()
                with redirect_stdout(StringIO()), redirect_stderr(said):
                    self.assertEqual(cli_main([*command, str(path)]), 1)
                self.assertIn("exists already, and is left as it is", said.getvalue())
            self.assertEqual([item.name for item in load_experiment_hdf5(other).items()], ["Co"])
            self.assertEqual(notes.read_text(), "my notes")
            for path in (root / "new.h5", project):  # (its own file: as without --output)
                with redirect_stdout(StringIO()):
                    self.assertEqual(cli_main([*command, str(path)]), 0)
                self.assertEqual([item.name for item in load_experiment_hdf5(path).items()], ["Fe", "Fe [bin]"])

    def test_cli_import_takes_no_dataset_out_of_an_experiment(self) -> None:
        # One of its datasets was taken, without a word of the others.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            PyAthinaSession(Experiment()).save(root / "a.h5")
            source = Experiment()
            for name in ("Fe", "Co"):
                source.add_stack(ImageStack(np.zeros((1, 4, 4))), name=name)
            PyAthinaSession(source).save(root / "b.h5")
            said = StringIO()
            with redirect_stdout(StringIO()), redirect_stderr(said):
                self.assertEqual(cli_main(["import", str(root / "a.h5"), str(root / "b.h5")]), 1)
            self.assertIn("b.h5 is an athina experiment", said.getvalue())
            self.assertEqual(load_experiment_hdf5(root / "a.h5").items(), [])

    def test_cli_import_names_several_files(self) -> None:
        # --name counted for nothing when there were two files.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            PyAthinaSession(Experiment()).save(root / "a.h5")
            files = [str(root / f"{name}.npy") for name in ("Fe", "Co")]
            for file in files:
                np.save(file, np.zeros((1, 2, 2)))
            with redirect_stdout(StringIO()):
                self.assertEqual(cli_main(["import", str(root / "a.h5"), *files, "--name", "Series"]), 0)
            names = [item.name for item in load_experiment_hdf5(root / "a.h5").items()]
            self.assertEqual(names, ["Series", "Series_0"])

    def test_session_save_updates_project_path(self) -> None:
        experiment = Experiment()
        session = PyAthinaSession(experiment)
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "saved.h5"
            self.assertEqual(
                session.save(destination).resolve(),
                destination.resolve(),
            )
            self.assertEqual(session.project_path, destination.resolve())
            self.assertEqual(len(load_experiment_hdf5(destination)), 0)

    def test_session_does_not_overwrite_imported_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.h5"
            source.touch()
            experiment = Experiment()
            experiment.add_stack(
                ImageStack(
                    np.zeros((1, 2, 2)),
                    name="source",
                    source_path=str(source),
                )
            )
            session = PyAthinaSession(experiment)

            with self.assertRaisesRegex(ValueError, "imported source"):
                session.save(source)

    def test_session_does_not_overwrite_the_images_of_an_xmcd_result(self) -> None:
        # Removed from the experiment since, only the result's record names them.
        with tempfile.TemporaryDirectory() as directory:
            files = [Path(directory) / f"w{index}.h5" for index in (1, 2)]
            experiment = Experiment()
            result = experiment.add_stack(ImageStack(np.zeros((1, 2, 3)), name="xmcd"))
            result.full_stack.data_array.attrs["pyathina_image_operations"] = [{
                "operation": "xmcd",
                "sources": {f"w{i}": {"name": path.stem, "system_path": str(path)} for i, path in enumerate(files, 1)},
            }]
            session = PyAthinaSession(experiment)
            for path in files:
                path.write_bytes(b"measured")
                with self.assertRaisesRegex(ValueError, "imported source"):
                    session.save(path)
                self.assertEqual(path.read_bytes(), b"measured")
            session.save(Path(directory) / "mine.h5")

    def test_session_does_not_overwrite_spectra_or_the_files_of_a_stack(self) -> None:
        # Only an image's own file was refused: a spectrum's, and every file
        # but the first of a stack made of several, were written over.
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            spectrum = folder / "Spectrum.dat"
            spectrum.write_text("# energy counts\n700 1\n701 2\n702 4\n", encoding="utf-8")
            images = [folder / f"im{index}.tif" for index in range(3)]
            for index, path in enumerate(images):
                tifffile.imwrite(path, np.full((4, 5), index, np.uint16))
            earlier = folder / "earlier.npy"
            np.save(earlier, np.zeros((2, 3)))
            files = [spectrum, *images, earlier]
            contents = [path.read_bytes() for path in files]

            experiment = Experiment()
            inside = experiment.create_folder("beamtime").folder_id
            experiment.add_profile(load_text_spectra(spectrum)[0], name="xas", kind="Text spectrum", parent_id=inside)
            experiment.add_stack(load_stacks_from_files(images), parent_id=inside)
            # The backup alone knows the file its data came from.
            item = experiment.add_stack(
                ImageStack(np.zeros((1, 2, 3)), name="map", source_path=str(earlier))
            )
            experiment.create_backup(item.item_id)
            experiment.update_stack(item.item_id, ImageStack(np.ones((1, 2, 3)), name="map"))
            item.original_stack = item.full_stack
            session = PyAthinaSession(experiment)

            other_names = [folder / "sub" / ".." / spectrum.name]
            (folder / "sub").mkdir()
            with contextlib.suppress(OSError):  # Windows may not allow it
                (folder / "link.h5").symlink_to(spectrum)
                other_names.append(folder / "link.h5")
            if (folder / "SPECTRUM.DAT").exists():  # the Mac and Windows ignore case
                other_names.append(folder / "SPECTRUM.DAT")
            for path in [*files, *other_names]:
                with self.subTest(path=path.name), self.assertRaisesRegex(
                    ValueError, "imported source"
                ):
                    session.save(path)
            here = os.getcwd()
            os.chdir(folder)
            try:
                with self.assertRaisesRegex(ValueError, "imported source"):
                    session.save("im2.tif")
            finally:
                os.chdir(here)
            self.assertEqual([path.read_bytes() for path in files], contents)
            # Any other file is written, and written again.
            session.save(folder / "mine.h5")
            session.save()
            self.assertEqual(len(load_experiment_hdf5(folder / "mine.h5")), 4)

    def test_a_stack_remembers_the_files_of_its_images(self) -> None:
        # Once the images were removed, Save wrote over the files that the
        # stack made of them holds.
        with tempfile.TemporaryDirectory() as directory:
            files = [Path(directory) / f"im{index}.tif" for index in range(4)]
            for index, path in enumerate(files):
                tifffile.imwrite(path, np.full((4, 5), index, np.uint16))
            experiment = Experiment()
            images = [
                experiment.add_stack(load_stacks_from_files(files[:3]), name="three"),
                experiment.add_stack(load_stacks_from_files(files[3:]), name="one"),
            ]
            made = experiment.stack_items([image.item_id for image in images])
            again = experiment.stack_items([made.item_id, images[1].item_id], name="again")
            for item in (*images, made):
                experiment.remove(item.item_id)
            project = Path(directory) / "mine.h5"
            PyAthinaSession(experiment).save(project)
            for opened in (experiment, load_experiment_hdf5(project)):
                self.assertEqual([item.name for item in opened.items()], [again.name])
                for path in files:
                    with self.assertRaisesRegex(ValueError, "imported source"):
                        PyAthinaSession(opened).save(path)
            self.assertEqual(int(tifffile.imread(files[2])[0, 0]), 2)

    def test_jupyter_support_explains_missing_optional_packages(self) -> None:
        controller = JupyterKernelController(
            PyAthinaSession(Experiment())
        )
        with patch.object(controller, "available", return_value=False):
            with self.assertRaisesRegex(
                RuntimeError,
                "requirements-jupyter.txt",
            ):
                controller.start()

    def test_a_jupyter_kernel_that_fails_is_not_said_to_run(self) -> None:
        # "Jupyter kernel started" appeared while ipykernel 7 refused to run it.
        class BrokenKernel:
            @classmethod
            def instance(cls):
                return cls()

            def initialize(self, _argv) -> None:
                raise AssertionError("not in this thread")

        kernelapp = ModuleType("ipykernel.kernelapp")
        kernelapp.IPKernelApp = BrokenKernel
        modules = {"ipykernel": ModuleType("ipykernel"), "ipykernel.kernelapp": kernelapp}
        controller = JupyterKernelController(PyAthinaSession(Experiment()))
        with patch.dict(sys.modules, modules), patch.object(controller, "available", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "did not start: not in this thread"):
                controller.start()
        self.assertTrue(controller.stop())

    @unittest.skipUnless(JupyterKernelController.available(), "needs ipykernel")
    def test_the_jupyter_kernel_answers_and_can_be_started_again(self) -> None:
        from jupyter_client import BlockingKernelClient

        experiment = Experiment()
        experiment.add_stack(ImageStack(np.ones((1, 2, 2)), name="img"))
        controller = JupyterKernelController(PyAthinaSession(experiment))
        self.addCleanup(controller.stop)
        own = sys.stdout, sys.excepthook
        folders = ("JUPYTER_RUNTIME_DIR", "JUPYTER_CONFIG_DIR", "JUPYTER_DATA_DIR", "IPYTHONDIR")
        with (
            tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory,
            patch.dict(os.environ, {folder: directory for folder in folders}),
        ):
            for name in ("first", "second"):
                client = BlockingKernelClient(connection_file=str(controller.start()))
                client.load_connection_file()
                client.start_channels()
                try:
                    client.wait_for_ready(timeout=20)
                    reply = client.execute_interactive(
                        f"session.add(data['img'].values * 2, name='{name}')",
                        timeout=20, output_hook=lambda _message: None,
                    )
                finally:
                    client.stop_channels()
                self.assertEqual(reply["content"]["status"], "ok")
                self.assertTrue(controller.stop())
        self.assertEqual([item.name for item in experiment.items()], ["img", "first", "second"])
        self.assertEqual((sys.stdout, sys.excepthook), own)

    @unittest.skipUnless(JupyterKernelController.available(), "needs ipykernel")
    def test_a_notebook_has_the_datasets_by_name(self) -> None:
        from jupyter_client import BlockingKernelClient

        experiment = Experiment()
        values = np.arange(24.0).reshape(2, 3, 4)
        w1 = experiment.add_stack(ImageStack(values.copy(), name="w1"))
        controller = JupyterKernelController(PyAthinaSession(experiment))
        self.addCleanup(controller.stop)
        folders = ("JUPYTER_RUNTIME_DIR", "JUPYTER_CONFIG_DIR", "JUPYTER_DATA_DIR", "IPYTHONDIR")

        def cell(code: str) -> str:
            said = []

            def hear(message) -> None:
                content = message["content"]
                if message["msg_type"] == "stream" and content["name"] == "stdout":  # (zmq warns on Windows)
                    said.append(content["text"].strip())
                elif message["msg_type"] == "execute_result":
                    said.append(content["data"]["text/plain"])
                elif message["msg_type"] == "error":
                    said.append(content["ename"])

            client.execute_interactive(code, timeout=20, output_hook=hear, stop_on_error=False)
            return " ".join(said)

        with (
            tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory,
            patch.dict(os.environ, {folder: directory for folder in folders}),
        ):
            client = BlockingKernelClient(connection_file=str(controller.start()))
            client.load_connection_file()
            client.start_channels()
            try:
                client.wait_for_ready(timeout=20)
                self.assertEqual(cell("w1.shape"), "(2, 3, 4)")
                self.assertEqual(cell("b = w1 * 2; float(b.max())"), "46.0")  # the notebook's own
                self.assertEqual(cell("w1[0] = -1; float(w1.min())"), "-1.0")  # its copy
                self.assertEqual(cell("float(w1.min())"), "-1.0")  # in the next cell too
                self.assertEqual(cell("w2"), "NameError")
                self.assertEqual([item.name for item in experiment.items()], ["w1"])
                np.testing.assert_array_equal(w1.stack.data, values)
                self.assertEqual(cell("session.add(b, name='b').name"), "'b'")
                self.assertIn("w1", cell("ls()"))  # not the disk's ls
                experiment.add_stack(ImageStack(np.ones((1, 2, 2)), name="w2"))
                self.assertEqual(cell("w2.shape"), "(1, 2, 2)")  # one that came later
            finally:
                client.stop_channels()
            self.assertTrue(controller.stop())
        self.assertEqual([item.name for item in experiment.items()], ["w1", "b", "w2"])
        np.testing.assert_array_equal(experiment.items()[1].stack.data, values * 2)
