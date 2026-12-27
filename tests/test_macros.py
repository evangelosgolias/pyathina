"""The user's macros (pyathina.macros): the file, what its functions ask for,
and what becomes of a run. The windows are in test_macro_windows."""

from __future__ import annotations

import re
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, shift as moved

from pyathina import macros
from pyathina.experiment import Experiment
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.macros import (
    REQUIRED,
    Dataset,
    MacroError,
    MacroFile,
    arguments_of,
    call_text,
    file_arguments,
    macros_in,
    many_of,
    run,
)
from pyathina.models import ImageStack
from pyathina.scripting import PyAthinaSession
from pyathina.wave_console import WaveConsole
from tests.test_console_steps import frames, stack_of

FILE = '''"""Mine."""
import numpy as np

FACTOR = 3

def _helper(w):
    return w * FACTOR

def tripled(stack):
    """Three times
    the stack.

    stack: any."""
    return _helper(stack)

@staticmethod
def decorated(file): return Load(file)

class Thing:
    def inside(self): pass

def tripled_again(stack, by=FACTOR): return stack * by
'''


class ReadingTests(unittest.TestCase):
    """What the menu shows comes from the text: nothing of it runs."""

    def test_the_functions_of_the_file_are_its_macros(self) -> None:
        found = macros_in(FILE)
        self.assertEqual([macro.name for macro in found], ["tripled", "decorated", "tripled_again"])
        self.assertEqual(found[0].text, "Three times the stack.")
        self.assertEqual(found[0].line, 9)
        self.assertEqual(found[0].call, "tripled(stack)")
        self.assertEqual(found[2].call, "tripled_again(stack, by=FACTOR)")
        self.assertTrue(found[1].source.startswith("@staticmethod\ndef decorated"))
        self.assertEqual([macro.name for macro in macros_in("def a(): pass\ndef b(): pass\ndef a(x): pass")], ["b", "a"])
        self.assertEqual(macros_in(""), [])

    def test_reading_never_runs_the_file(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path, trace = Path(folder) / "macros.py", Path(folder) / "ran"
            path.write_text(f"open({str(trace)!r}, 'w').close()\ndef one(): return 1\n", encoding="utf-8")
            file = MacroFile(path, dict)
            self.assertEqual([macro.name for macro in file.macros()], ["one"])
            self.assertEqual(file.macro("one").call, "one()")
            self.assertFalse(trace.exists())
            self.assertEqual(file.function("one")(), 1)
            self.assertTrue(trace.exists())

    def test_a_mistake_is_told_with_its_line_and_goes_with_it(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            file = MacroFile(Path(folder) / "sub" / "macros.py", dict)
            self.assertEqual((file.macros(), file.problem, file.exists()), ([], None, False))
            file.write("def one(): return 1\n\ndef two(:\n")
            self.assertEqual(file.macros(), [])
            self.assertEqual(file.problem.line, 3)
            with self.assertRaisesRegex(MacroError, "cannot be read") as caught:
                file.function("one")
            self.assertEqual(caught.exception.line, 3)
            file.write("def one(): return 1\n\ndef two(): return 2\n")
            self.assertEqual([macro.name for macro in file.macros()], ["one", "two"])
            self.assertIsNone(file.problem)
            file.write("def one(): return 1\n1 / 0\n")
            with self.assertRaisesRegex(MacroError, "did not run: ZeroDivisionError") as caught:
                file.function("one")
            self.assertEqual(caught.exception.line, 2)
            with self.assertRaisesRegex(MacroError, "There is no macro three"):
                file.function("three")
            file.path.write_bytes(b"\xff\xfe\x00 not text")
            self.assertEqual(file.macros(), [])
            self.assertIsNotNone(file.problem)

    def test_a_file_changed_elsewhere_is_read_again(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            file = MacroFile(Path(folder) / "macros.py", lambda: {"given": 7})
            file.write("n = 0\ndef one():\n    global n; n += given; return n\n")
            self.assertEqual([file.function("one")(), file.function("one")()], [7, 14])  # it ran once
            time.sleep(0.01)
            file.path.write_text("def one(): return 'other'\n")
            self.assertEqual(file.function("one")(), "other")


class ArgumentTests(unittest.TestCase):
    def kinds(self, text: str) -> dict:
        names: dict = {}
        exec("import typing, enum\nfrom pathlib import Path\n" + text, names)
        return {one.name: one for one in arguments_of(names["f"])}

    def test_an_argument_is_what_its_name_default_or_annotation_says(self) -> None:
        found = self.kinds(
            "def f(file, stack, flat_file, files, out_folder, n: int, x: float, on: bool, t: str, p: Path,\n"
            "      many: list[Path], a=1, b=1.5, c=True, d='text', e=None, reference_file=None, w2=None, g=(1, 2),\n"
            "      *rest, k=3, **more): pass"
        )
        self.assertEqual({name: one.kind for name, one in found.items()}, {
            "file": "file", "stack": "dataset", "flat_file": "file", "files": "files", "out_folder": "folder",
            "n": "whole", "x": "number", "on": "yes", "t": "text", "p": "file", "many": "files",
            "a": "whole", "b": "number", "c": "yes", "d": "text", "e": "value", "reference_file": "file",
            "w2": "value", "g": "value", "k": "whole",
        })
        self.assertTrue(found["n"].required)
        self.assertIs(found["file"].default, REQUIRED)
        self.assertEqual(found["g"].default, (1, 2))

    def test_which_take_files_shows_without_running_the_file(self) -> None:
        """For the scan list's menu: as arguments_of finds them once it ran."""
        text = (
            "import typing\nfrom pathlib import Path\n"
            "def a(file, stack, flat_file=None): pass\n"
            "def b(files, x=1): pass\n"
            "def c(plus_files: list[Path], minus_files: 'list[Path]' = None, *, paths=()): pass\n"
            "def d(stack): pass\n"
            "def e(p: Path, on: bool, out_folder): pass\n"
            "def f(file: ['x', 'y'], many: typing.List[Path] = None, side: typing.Literal['l'] = 'l'): pass\n"
            "def g(raw_file: str, count: int, files: bool): pass\n"
            "def h(flat_file='/a/b.dat', first=(1, 2), /): pass\n"
        )
        names: dict = {}
        exec(text, names)
        found = {}
        for macro in macros_in(text):
            found[macro.name] = file_arguments(macro)
            ran = [
                (one.name, one.kind) for one in arguments_of(names[macro.name])
                if one.kind == "files" or one.kind == "file" and one.required
            ]
            self.assertEqual(found[macro.name], ran, macro.call)
        self.assertEqual(found, {
            "a": [("file", "file")], "b": [("files", "files")], "c": [("plus_files", "files"), ("minus_files", "files")],
            "d": [], "e": [("p", "file")], "f": [("many", "files")], "g": [("raw_file", "file")], "h": [],
        })
        [macro] = macros_in("def one(files=ALL): pass")  # what it is shows only when the file runs
        self.assertEqual(file_arguments(macro), [])

    def test_what_is_beside_the_data_of_a_macro_from_history(self) -> None:
        def beside(*lines: str, arguments="a_files, b_files") -> list[str]:
            text = f"def m({arguments}):\n    'The steps of r, from its history.'\n" + "".join(f"    {line}\n" for line in lines)
            return sorted(macros.beside_the_data(macros_in(text)[0]))

        load = ("a = Load(a_files)", "b = Load(b_files)")
        self.assertEqual(beside(*load, "return a - b"), ["b_files"])
        self.assertEqual(beside(*load, "a -= b", "return a"), ["b_files"])
        self.assertEqual(beside(*load, "a[0] -= b[0]", "return a"), ["b_files"])
        self.assertEqual(beside(*load, "return (a - b) / (a + b)"), [])
        # The same in the lines of a history: the asymmetry had one of its two
        # scans, and with both selected the macro was not in the menu.
        self.assertEqual(beside(*load, "d = a - b", "s = a + b", "return d / s"), [])
        self.assertEqual(beside(*load, "d = a - b", "a += b", "d /= a", "return d"), [])
        self.assertEqual(beside(*load, "a += b", "return a"), [])
        # An image put into the stack left the stack itself free, and had its scan.
        self.assertEqual(beside(*load, "a[0] = b[0]", "return a"), [])
        # A dark image that is taken off the flat fields, too, is no data for their sum.
        self.assertEqual(
            beside(
                "w = Load(w_files)", "dark = Average(Load(dark_files))", "flat = (Load(f1_files) + Load(f2_files)) / 2 - dark",
                "return (w - dark) / flat", arguments="w_files, dark_files, f1_files, f2_files",
            ),
            ["dark_files", "f1_files", "f2_files"],
        )

    def test_choices(self) -> None:
        found = self.kinds(
            "class Color(enum.Enum):\n    red = 1\n    blue = 2\n"
            "def f(a: ['x', 'y'] = 'y', b: typing.Literal[1, 2] = 1, c: Color = Color.blue, method='Phase',\n"
            "      filter_name='gaussian', how='median', d: ('p', 'q') = 'other', e: ['m', 'n'] = 'm', g: 'nonsense here' = 3): pass"
        )
        self.assertEqual(found["a"].choices, ("x", "y"))
        self.assertEqual(found["a"].default, "y")
        self.assertEqual(found["b"].choices, (1, 2))
        self.assertEqual([one.name for one in found["c"].choices], ["red", "blue"])
        self.assertEqual(found["method"].choices, ("Correlation", "Phase", "Registration", "Feature"))
        self.assertIn("median", found["filter_name"].choices)
        self.assertEqual((found["how"].kind, found["how"].choices), ("text", ()))  # of a mean or a median, perhaps
        self.assertEqual(found["d"].choices, ("other", "p", "q"))  # its default is one of them
        self.assertEqual(found["g"].kind, "whole")

    def test_the_words_on_each_argument(self) -> None:
        found = self.kinds(
            "def f(file, n=1, m=2):\n    '''What it does: in short.\n\n    file: one stack,\n        or several\n"
            "    n: how many\n\n    m is not said.\n    '''\n"
        )
        self.assertEqual([one.hint for one in found.values()], ["one stack, or several", "how many", ""])

    def test_the_call_as_it_would_be_typed(self) -> None:
        arguments = list(self.kinds("def f(file, stack, n=1, method='Phase', on=False): pass").values())
        values = {"file": Path("/a/b c.tif"), "stack": Dataset("1", "W('x y')", "x y"), "n": 2, "method": "Phase", "on": True}
        self.assertEqual(
            call_text("f", arguments, values),
            f"f({str(Path('/a/b c.tif'))!r}, W('x y'), n=2, method='Phase', on=True)",
        )
        self.assertEqual([one.name for one in many_of(arguments)], ["file"])
        self.assertEqual([one.name for one in many_of(arguments[1:])], ["stack"])
        self.assertEqual(many_of(arguments[2:]), [])
        pair = list(self.kinds("def f(plus_file, minus_file, flat_file=None, stack=None): pass").values())
        self.assertEqual([one.name for one in many_of(pair)], ["plus_file", "minus_file"])


class RunTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.experiment = Experiment()
        self.console = WaveConsole(PyAthinaSession(self.experiment))
        self.file = MacroFile(self.folder / "macros.py", lambda: macros.names_for(self.console))
        self.console.macro_file = self.file
        self.values = frames()
        self.item = self.experiment.add_stack(stack_of(self.values, "w"))
        self.given = Dataset(self.item.item_id, "w", "w")

    def run_it(self, text: str, name: str, label=None, **values):
        self.file.write(text)
        return run(self.console, self.file, name, values, label)

    def names(self) -> list[str]:
        return [item.name for item in self.experiment.items()]

    def named(self, name: str):
        return next(item for item in self.experiment.items() if item.name == name)

    def test_what_it_returns_becomes_a_dataset_with_its_history(self) -> None:
        text = "def doubled(stack, by=2):\n    '''Doc.'''\n    return stack * by\n"
        done = self.run_it(text, "doubled", self.given, stack=self.given, by=4)
        self.assertEqual((done.done, done.names, done.label, done.error), (True, ["w_doubled"], "w", ""))
        made = self.named("w_doubled")
        self.assertEqual(done.made, [made.item_id])
        np.testing.assert_array_equal(np.asarray(made.stack.data), self.values * 4)
        self.assertEqual(made.stack.axis_units("x"), "µm")
        step = made.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(step["operation"], "macro")
        self.assertEqual(step["parameters"], {"command": "doubled(w, by=4)", "macro": text, "returned": None})
        self.assertEqual(step["sources"][0]["name"], "w")
        # The dataset is as it was, and Undo takes the run back.
        np.testing.assert_array_equal(np.asarray(self.item.stack.data), self.values)
        self.console._helpers["undo"]()
        self.assertEqual(self.names(), ["w"])

    def test_the_kinds_of_results(self) -> None:
        for text, names, value in (
            ("return [stack[0], stack[1]]", ["w_f_1", "w_f_2"], ""),
            ("return {'first': stack[0], 'rest': stack[1:]}", ["w_first", "w_rest"], ""),
            ("return float(stack.mean())", [], f"{float(self.values.mean(dtype=np.float64)):.8g}"),
            ("return 'a word'", [], "a word"),
            ("pass", [], ""),
            ("return stack", [], ""),  # as it was given
            ("return stack.values[0]", ["w_f"], ""),
            ("Keep(stack[0], 'kept'); return stack[1]", ["kept", "w_f"], ""),
        ):
            with self.subTest(text=text):
                done = self.run_it(f"def f(stack):\n    {text}\n", "f", self.given, stack=self.given)
                self.assertEqual((done.error, done.names), ("", names))
                if value:
                    self.assertAlmostEqual(float(done.value), float(value), places=2) if value != "a word" else self.assertEqual(done.value, value)
                self.assertEqual(self.names(), ["w", *names])
                self.console.take_back_to(0)
                self.assertEqual(self.names(), ["w"])

    def test_what_it_does_to_its_dataset_stays_in_it(self) -> None:
        """A flat field that a macro took the dark counts off lost them again with every file."""
        done = self.run_it("def f(stack):\n    stack *= 2\n", "f", self.given, stack=self.given)
        self.assertEqual((done.changed, done.names), ([], []))
        done = self.run_it("def f(stack):\n    stack[0] = 0\n    return stack\n", "f", self.given, stack=self.given)
        self.assertEqual((done.changed, done.names), ([], ["w_f"]))
        self.assertEqual(float(np.max(self.named("w_f").stack.data[0])), 0.0)
        np.testing.assert_array_equal(np.asarray(self.item.stack.data), self.values)
        # On purpose, it can: by the session, or by W.
        done = self.run_it("def f(stack):\n    session.replace(stack.name, stack.xr * 2)\n    w = W('w')\n    w += 1\n", "f", self.given, stack=self.given)
        self.assertEqual((done.error, done.changed), ("", ["w"]))
        np.testing.assert_allclose(np.asarray(self.item.stack.data), self.values * 2 + 1)

    def test_when_it_fails_nothing_of_it_stays(self) -> None:
        text = "def f(stack):\n    Keep(stack * 2, 'half done')\n    stack[0] = 0\n    print('here')\n    return {}['x']\n"
        done = self.run_it(text, "f", self.given, stack=self.given)
        self.assertEqual((done.done, done.line, done.said, done.error), (False, 5, "here", "KeyError: 'x'"))
        self.assertEqual(self.names(), ["w"])
        np.testing.assert_array_equal(np.asarray(self.item.stack.data), self.values)
        self.assertIsNone(self.console.last_step)

    def test_a_wild_drift_is_refused_and_an_own_error_is_not(self) -> None:
        text = "def f(stack, largest=None):\n    return Average(Drift(stack, largest=largest))\n"
        done = self.run_it(text, "f", self.given, stack=self.given, largest=3)
        self.assertTrue(done.refused)
        self.assertIn("more than the 3 px allowed", done.error)
        self.assertEqual(self.names(), ["w"])
        done = self.run_it(text, "f", self.given, stack=self.given, largest=None)
        self.assertEqual((done.names, done.refused), (["w_f"], False))
        self.assertRegex(done.said, r"^w: largest shift 6\.\d\d px \(layer 4\)$")
        steps = [step["operation"] for step in self.named("w_f").stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY]]
        self.assertEqual(steps, ["drift_correction", "macro"])

    def test_ending_the_program_and_cancel(self) -> None:
        done = self.run_it("def f():\n    raise SystemExit(1)\n", "f")
        self.assertIn("exit() is not for a macro", done.error)
        self.assertFalse(done.cancelled)
        done = self.run_it(
            "from pyathina.console_steps import Stopped\ndef f(stack):\n    Keep(stack, 'x')\n    try:\n        raise Stopped()\n"
            "    except Exception:\n        pass\n", "f", self.given, stack=self.given,
        )
        self.assertTrue(done.cancelled)
        self.assertEqual(self.names(), ["w"])

    def test_names_come_from_the_file_or_the_dataset(self) -> None:
        text = "def f(x):\n    return np.ones((3, 4))\n"
        self.run_it(text, "f", Path("/data/run 7/w034_CR.h5"), x=1)
        self.run_it(text, "f", Dataset("9", "W('root:raw:im.7')", "root:raw:im.7", "im.7"), x=1)
        self.run_it(text, "f", Dataset("9", "W('b.tif')", "b.tif"), x=1)
        self.run_it(text, "f", None, x=1)
        self.assertEqual(self.names(), ["w", "w034_CR_f", "im.7_f", "b_f", "f_result"])

    def test_a_result_does_not_hide_its_macro(self) -> None:
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO

        # Of a macro for a whole scan the dataset was called as the macro, which
        # could not be called in the console any more: 'Wave' is not callable.
        self.run_it("def summed(files):\n    return np.ones((3, 4))\n", "summed", None, files=[])
        with redirect_stdout(StringIO()) as out, redirect_stderr(out):
            self.console.push("again = summed([])")
        self.assertEqual(out.getvalue(), "")
        self.run_it("def parts(files):\n    return {'parts': np.ones((3, 4)), 'rest': np.ones((3, 4))}\n", "parts", None, files=[])
        self.assertEqual(self.names(), ["w", "summed_result", "again", "parts_result", "rest"])

    def test_the_console_knows_them_by_name(self) -> None:
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO

        from pyathina import console_hints, console_suggestions

        self.file.write("def halved(stack, by=2):\n    '''half of it'''\n    return stack / by\n\ndef average(w): return w[::-1]\n")
        out = StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            self.console.push("h = halved(w)")
            self.console.push("turned = average(w)")  # the macro, not athina's Average
        self.assertEqual(out.getvalue(), "")
        np.testing.assert_array_equal(np.asarray(self.named("h").stack.data), self.values / 2)
        self.assertEqual(self.named("turned").stack.data.shape, self.values.shape)
        step = self.named("h").stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual((step["operation"], step["parameters"]["command"]), ("macro", "h = halved(w)"))
        self.assertIn("return stack / by", step["parameters"]["macro"])
        self.assertEqual(console_hints.python(self.console, "z = halved(w, "), ("halved(stack, by=2)", "Half of it"))
        self.assertEqual(console_suggestions.python(self.console, "z = hal"), (4, ["halved"]))

    def test_how_its_images_lie_is_not_claimed(self) -> None:
        """A macro can turn an image over; athina asks then, it does not
        take the camera's place for granted."""
        from pyathina.image_frame import image_frame_record

        self.item.stack.data_array.attrs["source_format"] = "TIFF"
        known = image_frame_record(self.item.stack)
        self.run_it("def smooth(stack):\n    return stack[:, ::-1]\n", "smooth", self.given, stack=self.given)
        made = image_frame_record(self.named("w_smooth").stack)
        self.assertNotEqual(known, made)


class PathTests(unittest.TestCase):
    def test_the_file_is_the_users_and_a_tests_is_its_own(self) -> None:
        import os
        from unittest.mock import patch

        with patch.dict(os.environ, {"PYATHINA_SETTINGS_FILE": "/tmp/x/s.ini"}):
            os.environ.pop(macros.MACROS_FILE_ENV, None)
            self.assertEqual(macros.macros_path(), Path("/tmp/x/macros.py"))
            with patch.dict(os.environ, {macros.MACROS_FILE_ENV: "/tmp/y/mine.py"}):
                self.assertEqual(macros.macros_path(), Path("/tmp/y/mine.py"))
        with patch.dict(os.environ):
            os.environ.pop("PYATHINA_SETTINGS_FILE", None)
            os.environ.pop(macros.MACROS_FILE_ENV, None)
            path = macros.macros_path()
        self.assertEqual((path.name, path.parent.name), ("macros.py", "pyathina"))

    def test_an_opened_experiment_brings_no_macros(self) -> None:
        """What an experiment says of a macro is text: opening one never
        adds a command, nor runs a line."""
        import inspect

        from pyathina import app_macros, project_io

        self.assertNotIn("macro", inspect.getsource(project_io).casefold())
        self.assertNotIn("experiment.metadata", inspect.getsource(app_macros))

    def test_the_first_text_is_python_and_its_examples_run(self) -> None:
        found = macros_in(macros.FIRST_TEXT)
        self.assertEqual([macro.name for macro in found], ["averaged", "spectrum_of_region", "xmcd_from_files", "xmcd_of_stacks"])
        self.assertTrue(all(macro.text for macro in found))
        self.assertEqual([macro.name for macro in macros_in(macros.NEW_MACRO.format(name="mine"))], ["mine"])


class ExampleTests(unittest.TestCase):
    """The three examples the file begins with, on data with a known answer."""

    def test_averaged_spectrum_and_xmcd(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            experiment = Experiment()
            console = WaveConsole(PyAthinaSession(experiment))
            file = MacroFile(Path(folder) / "macros.py", lambda: macros.names_for(console))
            file.write(macros.FIRST_TEXT)
            values = frames()
            path = Path(folder) / "w1.npy"
            np.save(path, values)
            done = run(console, file, "averaged", {"file": path, "method": "Correlation", "reference": 0}, path)
            self.assertEqual((done.error, done.names), ("", ["w1_averaged"]))
            averaged = experiment.items()[0].stack.data[0]
            # Where every frame has values it is the first frame, with less noise.
            inside = (slice(12, -12), slice(12, -12))
            self.assertLess(np.std(averaged[inside] - values[0][inside]), 6.0)
            self.assertGreater(np.std(values.mean(axis=0)[inside] - values[0][inside]), 15.0)  # not so without
            item = experiment.add_stack(stack_of(values, "s"))
            given = Dataset(item.item_id, "s", "s")
            done = run(console, file, "spectrum_of_region", {"stack": given, "x": 3, "y": 4, "width": 5, "height": 6}, given)
            curve = next(one for one in experiment.items() if one.name == "s_spectrum_of_region")
            np.testing.assert_allclose(curve.profile.values, values[:, 4:10, 3:8].mean(axis=(1, 2), dtype=np.float64), rtol=1e-6)
            self.assertEqual(done.error, "")
            # Two images, the second of which has drifted.
            pair = [
                experiment.add_stack(stack_of(frames(np.array([place])) * factor, name))
                for name, place, factor in (("p", (0.0, 0.0), 1), ("m", (4.0, -3.0), 3))
            ]
            plus, minus = (Dataset(one.item_id, one.name, one.name) for one in pair)
            done = run(console, file, "xmcd_of_stacks", {"plus": plus, "minus": minus}, plus)
            self.assertEqual((done.error, done.names), ("", ["p_xmcd_of_stacks"]))
            found = experiment.items()[-1].stack.data[0][16:-16, 16:-16]
            np.testing.assert_allclose(found, np.full(found.shape, -0.5), atol=0.015)


class ManualTests(unittest.TestCase):
    """The functions printed in the manual (docs/macros.rst) run, and give what
    the page says."""

    def setUp(self) -> None:
        page = (Path(__file__).resolve().parents[1] / "docs" / "macros.rst").read_text(encoding="utf-8")
        blocks = re.findall(r"\.\. code-block:: python\n\n((?:   .*\n|\n)+)", page)
        self.text = "\n".join(textwrap.dedent(block) for block in blocks)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.experiment = Experiment()
        self.console = WaveConsole(PyAthinaSession(self.experiment))
        self.file = MacroFile(self.folder / "macros.py", lambda: macros.names_for(self.console))
        self.file.write(self.text)

    def test_xmcd_from_raw_images(self) -> None:
        """A known XMCD, on frames that drift, behind a detector's pattern."""
        rng = np.random.default_rng(11)
        pattern = 0.1 * np.sign(gaussian_filter(rng.normal(size=(168, 168)), 6.0))
        sample = gaussian_filter(rng.normal(size=(168, 168)), 3.0) * 400 + 1000
        flat = gaussian_filter(rng.normal(size=(1, 128, 128)), (0, 2, 2)) * 0.6 + 1.0
        paths = []
        # (The second series begins 3 px lower and 5 px further left.)
        for name, sign, begins in (("w1_CL", 1, (0, 0)), ("w2_CR", -1, (3, -5))):
            layers = [
                moved(sample * (1 + sign * pattern), np.add(shift, begins), order=1, mode="nearest")[20:-20, 20:-20]
                for shift in ((0, 0), (2, -3), (-4, 1))
            ]
            paths.append(self.folder / f"{name}.npy")
            np.save(paths[-1], (np.stack(layers) * flat).astype(np.float32))
        item = self.experiment.add_stack(stack_of(flat, "flat"))
        self.assertEqual([macro.name for macro in self.file.macros()], ["averaged", "normalise_drift_average_xmcd", "xmcd_from_raw", "spectra"])
        given = Dataset(item.item_id, "flat", "flat")
        done = run(self.console, self.file, "xmcd_from_raw", {"plus_file": paths[0], "minus_file": paths[1], "flat": given}, paths[0])
        self.assertEqual((done.error, done.names), ("", ["w1_CL_xmcd_from_raw"]))
        found = self.experiment.items()[-1].stack.data[0][12:-12, 12:-12]
        wanted = pattern[20:-20, 20:-20][12:-12, 12:-12]
        inside = np.abs(gaussian_filter(wanted, 3.0)) > 0.099  # beside the walls, where the frames' edges are soft
        self.assertGreater(inside.mean(), 0.2)
        np.testing.assert_allclose(found[inside], wanted[inside], atol=0.02)
        # Without the line that lays one onto the other, four pixels in ten are wrong.
        line = "    minus = Drift(minus, reference=plus)\n"
        self.assertEqual(self.text.count(line), 1)
        self.file.write(self.text.replace(line, ""))
        run(self.console, self.file, "xmcd_from_raw", {"plus_file": paths[0], "minus_file": paths[1], "flat": given}, paths[0])
        wrong = self.experiment.items()[-1].stack.data[0][12:-12, 12:-12]
        self.assertGreater(np.mean(np.abs(wrong[inside] - wanted[inside]) > 0.02), 0.35)
        self.console.take_back_to(0)
        self.file.write(self.text)
        run(self.console, self.file, "xmcd_from_raw", {"plus_file": paths[0], "minus_file": paths[1], "flat": given}, paths[0])
        # The history says all of it, though the two averages are gone.
        steps = self.experiment.items()[-1].stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY]
        self.assertEqual([step["operation"] for step in steps], ["xmcd", "macro"])
        for which in ("w1", "w2"):
            before = steps[0]["sources"][which]["history"]
            self.assertEqual(
                [step["operation"] for step in before],
                ["normalise_by_image", "drift_correction", *(["drift_correction"] if which == "w2" else [])],
            )
            np.testing.assert_allclose(before[1]["shifts_yx"], [(0, 0), (-2, 3), (4, -1)], atol=0.3)
        self.assertIn("def xmcd_from_raw(plus_file, minus_file, flat):", steps[-1]["parameters"]["macro"])
        self.assertEqual(steps[-1]["parameters"]["files"], [str(path) for path in paths])

    def test_spectra_with_their_text_files(self) -> None:
        values = frames()
        item = self.experiment.add_stack(stack_of(values, "s1", np.arange(5) + 700.0, "eV"))
        given = Dataset(item.item_id, "s1", "s1")
        done = run(self.console, self.file, "spectra", {
            "stack": given, "folder": self.folder, "x": 10, "y": 10, "width": 20, "height": 20,
        }, given)
        self.assertEqual((done.error, done.names), ("", ["s1_spectra"]))
        written = np.loadtxt(self.folder / "s1_spectrum.txt", comments="#", skiprows=8)
        np.testing.assert_allclose(written[:, 1], values[:, 10:30, 10:30].mean(axis=(1, 2), dtype=np.float64), rtol=1e-6)
        np.testing.assert_array_equal(written[:, 0], np.arange(5) + 700.0)

    def test_a_macro_for_a_scan(self) -> None:
        """That of docs/scan_list.rst: all files of a scan as one list."""
        page = (Path(__file__).resolve().parents[1] / "docs" / "scan_list.rst").read_text(encoding="utf-8")
        [block] = re.findall(r"\.\. code-block:: python\n\n((?:   .*\n|\n)+)", page)
        self.file.write(textwrap.dedent(block))
        [macro] = self.file.macros()
        self.assertEqual(file_arguments(macro), [("files", "files")])
        values, paths = frames(), [self.folder / f"20260610_1200{number:02}-20260610-0390.npy" for number in range(5)]
        for path, layer in zip(paths, values):
            np.save(path, layer)
        done = run(self.console, self.file, macro.name, {"files": paths, "method": "Phase"})
        self.assertEqual((done.error, done.names), ("", ["averaged_scan_result"]))
        found = self.experiment.items()[-1].stack.data
        self.assertEqual(found.shape, (1, 128, 128))
        self.assertLess(float(np.std((found[0] - values[0])[12:-12, 12:-12])), 6.0)  # its drift is corrected


if __name__ == "__main__":
    unittest.main()
