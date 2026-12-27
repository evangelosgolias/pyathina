from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pyathina.experiment import Experiment
from pyathina.file_checks import whole_path
from pyathina.io import import_remarks, load_stack_auto
from pyathina.project_io import is_experiment_file, load_experiment_hdf5, save_experiment_hdf5
from pyathina.scripting import PyAthinaSession


def _parameter(value: str) -> tuple[str, Any]:
    key, separator, raw = str(value).partition("=")
    if not separator or not key.strip():
        raise argparse.ArgumentTypeError(
            "Parameters must use name=value syntax."
        )
    # As Python writes them too: "False" was a text, and counted as true.
    raw = {"True": "true", "False": "false", "None": "null"}.get(raw.strip(), raw)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = raw
    return key.strip(), parsed


def _load_session(path: str | Path) -> PyAthinaSession:
    project = Path(path).expanduser().resolve()
    if not project.is_file():
        raise FileNotFoundError(f"There is no experiment {project}.")
    experiment = load_experiment_hdf5(project)
    return PyAthinaSession(
        experiment,
        project_path=project,
        interface="cli",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyathina",
        description="Script and batch-process athina experiments.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    new = commands.add_parser("new", help="Create an empty experiment.")
    new.add_argument("experiment")

    listing = commands.add_parser("list", help="List experiment datasets.")
    listing.add_argument("experiment")

    info = commands.add_parser("info", help="Inspect one dataset.")
    info.add_argument("experiment")
    info.add_argument("dataset")

    operations = commands.add_parser(
        "operations",
        help="List scripting operations.",
    )
    operations.set_defaults(command="operations")

    importing = commands.add_parser(
        "import",
        help="Import image files into an experiment.",
    )
    importing.add_argument("experiment")
    importing.add_argument("files", nargs="+")
    importing.add_argument(
        "--name",
        help="Name of the dataset instead of the file's; with several files, numbers follow it.",
    )

    apply = commands.add_parser(
        "apply",
        help="Apply an operation and save a derived dataset.",
    )
    apply.add_argument("experiment")
    apply.add_argument("operation")
    apply.add_argument("dataset")
    apply.add_argument("--name")
    apply.add_argument(
        "--param",
        action="append",
        type=_parameter,
        default=[],
        metavar="NAME=VALUE",
        help="Operation parameter; JSON values are accepted.",
    )
    apply.add_argument(
        "--output",
        help="Save to a new experiment file instead of updating the input; a file that exists is refused.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        # Into a file or a pipe Windows writes with its code page: a name with
        # a letter it does not have made an error of an import that was done.
        sys.stdout.reconfigure(errors="backslashreplace")
    try:
        return _run(args)
    except (KeyError, ValueError, OSError, IndexError, TypeError) as error:
        # A dataset, file or parameter that is not right: said in a line, as
        # argparse says what it cannot parse, not as a Python traceback.
        message = error.args[0] if isinstance(error, KeyError) and error.args else error
        print(f"pyathina cli: error: {message}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace) -> int:
    if args.command == "new":
        path = Path(args.experiment).expanduser()
        if path.exists():
            raise FileExistsError(f"{path} exists already, and is left as it is.")
        destination = save_experiment_hdf5(Experiment(), path)
        print(destination)
        return 0
    if args.command == "operations":
        print("\n".join(PyAthinaSession.operations()))
        return 0

    session = _load_session(args.experiment)
    if args.command == "list":
        for entry in session.list():
            shape = "x".join(str(value) for value in entry["shape"])
            print(
                f"{entry['id']}\t{entry['path']}\t"
                f"{entry['kind']}\t{shape}"
            )
        return 0
    if args.command == "info":
        item = session.resolve(args.dataset)
        print(
            json.dumps(
                {
                    "id": item.item_id,
                    "name": item.name,
                    "path": session.experiment.item_path(item.item_id),
                    "kind": item.kind,
                    "added_utc": item.added_utc,
                    "metadata": dict(item.metadata),
                },
                indent=2,
                default=str,
            )
        )
        return 0
    if args.command == "import":
        imported = []
        for index, source in enumerate(args.files):
            # (By the name given: a link is not named after the file it leads to,
            # which may have no ending.)
            if is_experiment_file(source):
                raise ValueError(f"{source} is an athina experiment: open it, or drag datasets out of it (File > Import > Browse Experiment…)")
            stack = load_stack_auto(source)
            name = args.name or stack.name  # (of several files, those after the first get a number)
            imported.append(
                session.add(
                    stack,
                    name=name,
                    operation="import",
                    parameters={"source_path": str(whole_path(source))},
                )
            )
        session.save()
        for item in imported:
            print(f"{item.item_id}\t{item.name}")
        remarks = import_remarks(item.full_stack for item in imported)
        if remarks:  # what a file lacks
            print(f"pyathina cli: {remarks.removeprefix('; ')}", file=sys.stderr)
        return 0
    if args.command == "apply":
        parameters = dict(args.param)
        output = whole_path(args.output) if args.output else None
        if output is not None and output != session.project_path and output.exists():
            raise FileExistsError(f"{args.output} exists already, and is left as it is.")
        item = session.apply(
            args.operation,
            args.dataset,
            name=args.name,
            **parameters,
        )
        destination = session.save(args.output)
        print(f"{item.item_id}\t{item.name}\t{destination}")
        return 0
    raise RuntimeError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
