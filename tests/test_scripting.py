from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pyathina.cli import main as cli_main
from pyathina.experiment import Experiment
from pyathina.models import ImageStack
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from pyathina.scripting import (
    SCRIPT_OPERATION_METADATA_KEY,
    PyAthinaSession,
)
from pyathina.scripting_ui import JupyterKernelController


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
        self.assertEqual(
            provenance["sources"][0]["item_id"],
            source.item_id,
        )
        self.assertEqual(provenance["parameters"], {"z": 1, "y": 2, "x": 3})
        self.assertEqual(changed, [result])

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
