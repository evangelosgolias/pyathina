"""ls, ll, cd, pwd, mkdir, rmdir, rm, mv and cp in the console's Python mode, on
the data folders and datasets of the experiment, and the question before a
command deletes files on the disk.

No test here deletes a file, whatever athina's question does. A command for the
disk goes to :class:`_Process`, which stands in for every program and only keeps
what would have run. Where a real shell is needed, to see that it asks, the only
``rm`` it can find is a script that writes down its words (:func:`only_a_recorder`),
and all that is named lies in the folder of the test.
"""

from __future__ import annotations

import contextlib
import io
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox, QProgressDialog

from pyathina import disk_deletion, wave_console
from pyathina.analysis import ANALYSIS_METADATA_KEY, get_analysis_metadata
from pyathina.experiment import Experiment
from pyathina.folder_commands import CALL, as_word, translated
from pyathina.models import ImageStack
from pyathina.scripting import PyAthinaSession
from pyathina.scripting_ui import ipython_available
from pyathina.wave_console import WaveConsole, WavesByName
from tests.main_window_case import MainWindowTestCase
from tests.test_ipython_console import NEEDS, POSIX, _Console

if ipython_available():
    from pyathina import ipython_shell


def in_place(test: unittest.TestCase, stand_in) -> object:
    """A patch for the length of ``test``."""
    test.addCleanup(stand_in.stop)
    return stand_in.start()


class _Process:
    """Instead of subprocess.Popen: the command is kept in ``ran``, not run."""

    ran: list = []
    pid = None  # (nothing to end)
    returncode = 0

    def __init__(self, command, *_args, **_options) -> None:
        self.ran.append(command)
        self.stdin, self.stdout, self.stderr = io.BytesIO(), io.BytesIO(), None

    def poll(self) -> int:
        return 0

    def wait(self, timeout=None) -> int:
        return 0


class TranslatedTests(unittest.TestCase):
    """Which lines are commands, and that the others stay letter for letter."""

    def test_commands(self) -> None:
        for typed, wanted in (
            ("ls", f"{CALL}('ls')"),
            ("cd ..", f"{CALL}('cd ..')"),
            ("cd -", f"{CALL}('cd -')"),
            ("rm *", f"{CALL}('rm *')"),
            ("cp * raw", f"{CALL}('cp * raw')"), ("mv -v * raw", f"{CALL}('mv -v * raw')"),
            ("rm -r test1  # why", f"{CALL}('rm -r test1')  # why"),
            ("mkdir a && cd a; x = 1", f"{CALL}('mkdir a'); {CALL}('cd a'); x = 1"),
            ('mkdir "my data; 2"', f"{CALL}('mkdir \"my data; 2\"')"),
            ("mkdir 2nd", f"{CALL}('mkdir 2nd')"),
            ("for k in range(3):\n    mkdir run{k}\n    print(k)", f"for k in range(3):\n    {CALL}('mkdir run{{k}}')\n    print(k)"),
            ("!ls 'x\ncd raw", f"!ls 'x\n{CALL}('cd raw')"),
            ("files = !ls\n%timeit x\nls", f"files = !ls\n%timeit x\n{CALL}('ls')"),
            ("ls | grep x", f"{CALL}('ls | grep x')"),  # (it says that this is for the disk)
        ):
            with self.subTest(typed):
                self.assertEqual(translated(typed), wanted)

    def test_python(self) -> None:
        for typed in (
            "cp - cm", "ls = 3", "ls += 1", "ls: int = 3", 'cd("raw")', "cd(\n'raw')", "cp * 2 + 1 = x", "cp[0]", "rm, x = 1, 2", "xls", "ls_2", "cp >= 2",
            "cp -cm", "cp *cm", "cp if x else cm", "mv is None", "cp > 0.5", "cp | cm",  # (Python says that there is no cp)
            "%cd raw", "!mkdir x", "%%bash\nls\nmkdir x", "text = '''\nls\nmkdir test1\n'''", "f(\nls\n)", "x = [\ncd,\npwd\n]", "print('a')  # ls",
        ):
            with self.subTest(typed):
                self.assertEqual(translated(typed), typed if typed != "cp * 2 + 1 = x" else f"{CALL}('cp * 2 + 1 = x')")

    def test_a_dataset_or_variable_of_that_name(self) -> None:
        """cp and cm are what these images are called."""
        taken = {"cp", "ls"}.__contains__
        for typed in ("cp - cm", "cp -cm", "cp", "ls", "cp *cm", "cp | cm", "cp > 3", "xmcd = (cp - cm) / (cp + cm)"):
            with self.subTest(typed):
                self.assertEqual(translated(typed, taken), typed)
        self.assertEqual(translated("cp w1 w2", taken), f"{CALL}('cp w1 w2')")  # no Python
        self.assertEqual(translated("cp -r raw old", taken), f"{CALL}('cp -r raw old')")
        for cell in (  # named in the cell itself
            "cp = w1 * 2\ncp -cm", "rm, sd = w1.mean(), w1.std()\nrm * w1", "cp, cm = w1[0] * 1, w2[0] * 1\ncp", 'Duplicate(w1, "cp")\ncp',
            "for name, cp in pairs:\n    cp", "def f(cp):\n    cp -1", "with a as cp:\n    cp",
        ):
            with self.subTest(cell):
                self.assertEqual(translated(cell), cell)

    def test_python_that_goes_on_in_the_next_line(self) -> None:
        taken = {"cp"}.__contains__
        for cell in ("cp * np.array([1.0,\n    2.0])", "cp \\\n    - cm", "cp / (cm + 1\n    + 2)"):
            with self.subTest(cell):
                self.assertEqual(translated(cell, taken), cell)

    def test_texts_and_lines_of_ipython(self) -> None:
        for cell in ('q = """Shall we go on?\nls\ncd raw\n"""', 'a = """\n%d"""\nb = """\nls\n"""', "x = f(a,\n  %b\nls\n)", '"""Doc?\nmkdir x\n"""'):
            with self.subTest(cell):
                self.assertEqual(translated(cell), cell)
        for cell, wanted in (
            ('print("%s"\n      % (1,))\nmkdir raw', f'print("%s"\n      % (1,))\n{CALL}(\'mkdir raw\')'),
            ("mkdir raw  # ok?\nls", f"{CALL}('mkdir raw')  # ok?\n{CALL}('ls')"),
            ("w1?\nls", f"w1?\n{CALL}('ls')"),
            (f"{CALL}('mkdir raw')\nls", f"{CALL}('mkdir raw')\n{CALL}('ls')"),
            ("rm [ab]*", f"{CALL}('rm [ab]*')"), ("mv [wt]1 raw", f"{CALL}('mv [wt]1 raw')"),
            ("ls :raw; cd ::", f"{CALL}('ls :raw'); {CALL}('cd ::')"),
            ("!mkdir a && \\\n  cd a && \\\n  ls\nls", f"!mkdir a && \\\n  cd a && \\\n  ls\n{CALL}('ls')"),  # one line of the shell, and ls
            ("files = !ls \\\n  ls\ncd raw", f"files = !ls \\\n  ls\n{CALL}('cd raw')"),
            ("# rm: the old ones, then ls\nrm\nls -l", f"# rm: the old ones, then ls\n{CALL}('rm')\n{CALL}('ls -l')"),
            ("mkdir it\\'s; cd it\\'s", f'{CALL}("mkdir it\\\\\'s"); {CALL}("cd it\\\\\'s")'),
        ):
            with self.subTest(cell):
                self.assertEqual(translated(cell), wanted)


class CommandsTests(unittest.TestCase):
    """On the plain console: no shell is near, only the experiment."""

    def setUp(self) -> None:
        self.experiment = Experiment()
        values = np.random.default_rng(2)
        for name, layers in (("w1", 1), ("w2", 3), ("my wave", 2), ("tmp1", 1), ("tmp2", 1)):
            self.experiment.add_stack(ImageStack(values.random((layers, 4, 5)).astype(np.float32), name=name), name=name)
        self.console = WaveConsole(PyAthinaSession(self.experiment))
        self.asked: list[str] = []
        self.answer = True
        self.console.folder_commands.ask = lambda text: (self.asked.append(text), self.answer)[1]

    def run_line(self, line: str) -> str:
        said = io.StringIO()
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            self.console.push(line)
        return said.getvalue().strip()

    def tree(self, folder=None) -> dict:
        """Every folder and dataset, with its numbers."""
        folder = folder or self.experiment.root_folder()
        inside: dict = {f"{one.name}/": self.tree(one) for one in self.experiment.folders(folder.folder_id)}
        for item in self.experiment.items(folder.folder_id):
            data = item.full_stack.data if item.full_stack is not None else item.profile.values
            inside[item.name] = round(float(np.asarray(data).sum()), 5)
        return inside

    def names(self, *path: str) -> list[str]:
        there = self.tree()
        for name in path:
            there = there[f"{name}/"]
        return sorted(there)

    def test_a_session(self) -> None:
        self.assertEqual(self.run_line("mkdir test1"), "")
        self.assertEqual(self.run_line("cd test1"), "root:test1")
        self.run_line("a = np.arange(5.0)")
        self.assertEqual(self.run_line("pwd"), "root:test1")
        self.assertIn("a  ", self.run_line("ls"))
        self.assertRegex(self.run_line("ll"), r"a\s+line\s+5\s+float64\s+40 B")
        self.run_line("cd ..")
        self.assertEqual(self.names("test1"), ["a"])
        self.assertRegex(self.run_line("ll"), r"test1/\s+folder\s+1 dataset\s+40 B")
        self.assertIn("not empty", self.run_line("rmdir test1"))
        self.run_line("mv w1 'my wave' test1")
        self.assertEqual(self.names("test1"), ["a", "my wave", "w1"])
        self.run_line("cp test1/w1 w1_again")
        self.assertEqual(self.tree()["w1_again"], self.tree()["test1/"]["w1"])
        self.run_line("cp -r test1 test2; mv test2 test1; rm test1/a")
        self.assertEqual(self.names("test1"), ["my wave", "test2/", "w1"])
        self.assertEqual(self.names("test1", "test2"), ["a", "my wave", "w1"])
        self.run_line("cd root:test1:test2")
        self.assertEqual(self.run_line("cd -"), "root")

    def test_igors_paths(self) -> None:
        self.run_line("mkdir :test1; mkdir :test1:in; mv :w1 :test1:")
        self.assertEqual(self.names("test1"), ["in/", "w1"])
        self.assertEqual(self.run_line("cd :test1:in"), "root:test1:in")
        self.assertEqual(self.run_line("cd ::"), "root:test1")
        self.assertIn("in/", self.run_line("ls :"))
        self.assertEqual(self.run_line("cd :::"), "root")

    def test_the_folder_one_is_in_goes_with_undo(self) -> None:
        self.run_line("mkdir raw")
        self.run_line("cd raw")
        self.run_line("Undo()")
        self.assertEqual((self.run_line("pwd"), "raw/" in self.names()), ("root", False))

    def test_what_changes_nothing_says_why(self) -> None:
        self.run_line("mkdir raw; mkdir raw/inner")
        before = self.tree()
        for line, said in (
            ("mkdir raw", "already"), ("mkdir Raw", "already"), ("mkdir a/b", "no data folder a."), ("mkdir x*", "goes in quotes"),
            ("mkdir ''", "a name is empty"), ("mkdir", "what?"), ("rm", "what?"),
            ("rm nothing", "no nothing here"), ("rm w1 nothing", "no nothing here"), ("rm raw", "rm -r raw"), ("rm x*", "nothing here"),
            ("rm -r root", "stays"), ("rm ..", "stays"), ("rmdir w1", "is a dataset"), ("mv w1 w2", "already, and it stays"), ("cp w1 W2", "already, and it stays"),
            ("mv w1 w2 other", "no data folder other"), ("cp raw raw2", "cp -r raw raw2"), ("mv raw raw/inner", "cannot go into itself"), ("mv w1", "where to?"),
            ("cd nowhere", "no data folder nowhere"), ("cd ~/data", "on the disk"), ("ls /", "on the disk"), ("rm -x w1", "no -x"),
            ("rm w1 > x", "for commands on the disk"), ("ls | grep w", "for commands on the disk"), ("rm 'w1", "quote is not closed"),
            ("mkdir {missing}", "no variable missing"),
        ):
            with self.subTest(line):
                self.assertIn(said, self.run_line(line))
                self.assertEqual(self.tree(), before)
        self.run_line("cd raw/inner")
        self.assertIn("you are in raw", self.run_line("rm -r root:raw"))
        self.assertEqual(self.tree(), before)

    def test_much_at_once_asks_first(self) -> None:
        self.run_line("mkdir -p raw/2026; mv w1 w2 raw/2026")
        before = self.tree()
        self.answer = False
        for line in ("rm -r raw", "rm tmp*", "rm *"):
            self.assertIn("nothing was removed", self.run_line(line))
        self.assertEqual((len(self.asked), self.tree()), (3, before))
        self.assertIn("2 datasets", self.asked[0])
        self.asked.clear()
        self.run_line("rm tmp1; mkdir empty; rm -r empty; rm -rf raw")  # one by name, an empty one, told not to ask
        self.assertEqual((self.asked, self.names()), ([], ["my wave", "tmp2"]))
        self.run_line("Undo()")
        self.assertEqual(self.tree(), before)

    def test_undo_gives_back_what_was_there(self) -> None:
        """Random series of commands, each one step."""
        pool = (
            "mkdir {a}", "mkdir {b}", "mkdir -p {a}/{b}", "mv {w} {a}", "mv {a}/{w} {w}3", "mv {a} {b}", "mv {w} {b}x", "cp {w} {a}", "cp {w} {w}c",
            "cp -r {a} {b}", "rm {w}", "rm -r {a}", "rmdir {b}", "rm t*", "rm -r m* t*", "mv {a}/{b} .", "cp -r {a} {a}/{b}",
        )
        for seed in range(12):
            self.setUp()
            rng, states = np.random.default_rng(seed), []
            for _ in range(80):
                values = {"a": rng.choice(["p", "q", "r"]), "b": rng.choice(["p", "q", "s"]), "w": rng.choice(["w1", "w2", "tmp1", "'my wave'"])}
                line, before = str(rng.choice(pool)).format(**values), self.tree()
                self.run_line(line)
                if self.tree() != before:
                    states.append((line, before))
            self.assertGreater(len(states), 10)
            for line, before in reversed(states[-10:]):
                self.run_line("Undo()")
                with self.subTest(seed=seed, line=line):
                    self.assertEqual(self.tree(), before)

    def test_a_variable_in_a_name(self) -> None:
        self.run_line("k = 7; name = 'my data'; star = 't*'; d = {'a': 1}")
        self.run_line("mkdir run{k} old_$k n{k + 1:03d} {name} {{k}} {raw,fits}{k} x{d['a']}")
        folders = ["fits7/", "my data/", "n008/", "old_7/", "raw7/", "run7/", "x1/", "{k}/"]
        self.assertEqual([name for name in self.names() if name.endswith("/")], folders)
        self.assertIn("no t* here", self.run_line("rm {star}"))  # a value is no pattern
        self.assertIn("cannot be worked out", self.run_line("mkdir {k:zz}"))
        self.assertEqual([name for name in self.names() if name.endswith("/")], folders)

    # ............................................... found by the first review
    def test_two_of_one_name_do_not_go_together(self) -> None:
        self.run_line("mkdir a b all; cp w1 a/cp; cp w2 b/cp")
        before = self.tree()
        for line in ("mv a/* b/* all", "cp a/* b/* all", "cp a/cp b/cp all"):
            self.assertIn("two of them are called cp", self.run_line(line))
            self.assertEqual(self.tree(), before)
        self.assertIn("already, and it stays", self.run_line("cp w1 ' w2'"))
        self.assertEqual(self.tree(), before)

    def test_what_a_loop_has_changed_is_copied(self) -> None:
        before = self.tree()
        for line in ("for k in range(3):", "    w2[k] = 0", "    cp w2 step{k}", ""):
            self.run_line(line)
        layers = {item.name: [bool(layer.any()) for layer in item.full_stack.data] for item in self.experiment.items()}
        self.assertEqual([layers[name] for name in ("step0", "step1", "step2")], [[False, True, True], [False, False, True], [False, False, False]])
        self.assertEqual(layers["w2"], layers["step2"])
        self.run_line("Undo()")
        self.assertEqual(self.tree(), before)
        self.run_line("cd .; w2[0] = 0; cp w2 w4")
        self.assertEqual(self.tree()["w4"], self.tree()["w2"])

    def test_the_advice_names_the_right_thing(self) -> None:
        self.run_line("mkdir raw a b a/raw 'my data' 'my data/in'; cp w1 raw; cp w1 a/raw; cp w1 'my data/in'")
        for line, advice in (
            ("mv w1 raw", "rm root:raw:w1 removes it"), ("cp a/raw b", "cp -r root:a:raw b copies"), ("rm a/raw", "rm -r root:a:raw removes"),
            ("rmdir a/raw", "rm -r root:a:raw removes"), ("mv a/raw .", "rm -r raw removes it"), ("rm 'my data/in'", "rm -r root:'my data':in removes"),
        ):
            with self.subTest(line):
                self.assertIn(advice, self.run_line(line))
        self.assertEqual(self.run_line("cd root:'my data':in"), "root:my data:in")  # a path can be typed as it is written
        self.assertEqual(self.run_line("cd \"root:a\""), "root:a")

    def test_undo_when_the_name_is_taken_by_now(self) -> None:
        self.run_line("mkdir raw")
        self.run_line("mv raw old")
        self.experiment.create_folder("raw", parent_id=self.experiment.root_folder_id)  # in the Data Browser
        self.assertIn("The data folder raw is called raw_0", self.run_line("Undo()"))
        self.assertEqual([name for name in self.names() if name.endswith("/")], ["raw/", "raw_0/"])
        self.run_line("mv w1 w2 tmp1 raw")
        self.experiment.add_stack(ImageStack(np.zeros((1, 4, 5), np.float32), name="w2"), name="w2")
        self.assertIn("w2 is called w2_0: there is another w2 by now.", self.run_line("Undo()"))
        self.assertEqual(self.names("raw"), [])
        self.assertEqual(self.names(), ["my wave", "raw/", "raw_0/", "tmp1", "tmp2", "w1", "w2", "w2_0"])
        self.run_line("rm -r raw")
        self.experiment.create_folder("raw", parent_id=self.experiment.root_folder_id)
        self.run_line("cd raw_0")
        self.assertIn("is called raw_1", self.run_line("Undo()"))
        self.assertEqual(self.run_line("pwd"), "root:raw_0")  # one stays where one is

    def test_a_name_that_is_there_only_when_the_line_runs(self) -> None:
        self.run_line("mkdir scan1; cp w1 scan1/cp")
        self.assertIn("<Wave 'cp'", self.run_line("cd scan1; cp"))
        self.assertIn("<Wave 'cp'", self.run_line("cd ..; cd scan1; cp -1"))
        self.run_line("cd ..")
        self.run_line("rm, sd = w1.mean(), w1.std()")
        self.assertIn("<Wave", self.run_line("rm * w1"))
        self.assertIn("w1", self.names())
        self.run_line("mv = None")
        self.assertEqual(self.run_line("mv"), "")  # as None is shown

    def test_undo_says_what_it_did(self) -> None:
        root = self.experiment.root_folder_id
        self.run_line("rm w1")
        self.experiment.add_stack(ImageStack(np.zeros((1, 4, 5), np.float32), name="w1"), name="w1")
        self.assertIn("w1 is called w1_0", self.run_line("Undo()"))
        self.run_line("mkdir a; mv w2 a")
        self.run_line("cd a; mv w2 ..")
        self.run_line("cd ..")
        self.experiment.remove_folder(self.console.resolve_folder("a").folder_id)  # in the Data Browser
        self.assertEqual(self.run_line("Undo()"), "w2 stays in root: the folder it was in is gone.")
        self.run_line("Undo()")
        self.run_line("mkdir b")
        self.experiment.move_item(self.console.find_wave("w2").item_id, self.console.resolve_folder("b").folder_id)
        self.assertEqual(self.run_line("Undo()"), "The data folder b stays: there is something in it by now.")
        self.experiment.create_backup(self.console.find_wave("my wave").item_id)
        self.run_line("mv 'my wave' y")
        self.experiment.add_stack(ImageStack(np.zeros((1, 4, 5), np.float32), name="my wave_undo"), name="my wave_undo")
        self.assertRegex(self.run_line("Undo()"), "^my wave is called y: .*backup")
        self.run_line("mv tmp1 b")
        self.experiment.create_backup(self.console.find_wave("tmp1", self.console.resolve_folder("b").folder_id).item_id)
        self.assertRegex(self.run_line("Undo()"), "^tmp1 stays in root:b: .*backup")
        self.assertEqual(self.experiment.root_folder_id, root)

    def test_what_fails_leaves_no_step(self) -> None:
        for name in ("tmp1", "tmp2"):
            self.experiment.create_backup(self.console.find_wave(name).item_id)
        self.run_line("mkdir last")
        self.run_line("mv w1 q_undo")
        self.assertIn("would be called q_undo", self.run_line("mv tmp1 q"))
        self.run_line("Undo()")
        self.assertIn("w1", self.names())  # the step before, at once

    def test_a_wave_that_is_renamed_goes_on(self) -> None:
        for line in ("def change(w):", "    w[0] = 5", "    Rename(w, 'x')", "    w[1] = 6", ""):
            self.run_line(line)
        self.run_line("change(w2)")
        self.assertEqual([float(layer.max()) for layer in self.console.find_wave("x").full_stack.data[:2]], [5.0, 6.0])
        for line in ("for _w in [x]:", "    mv x y", "    _w *= 100", ""):
            self.run_line(line)
        self.assertEqual([float(layer.max()) for layer in self.console.find_wave("y").full_stack.data[:2]], [500.0, 600.0])
        self.run_line("Undo()")
        self.assertEqual(float(self.console.find_wave("x").full_stack.data[1].max()), 6.0)

    def test_a_renamed_wave_is_not_compared_again_and_again(self) -> None:
        """Each rename compared all waves of the loop until then."""
        for number in range(30):
            self.experiment.add_stack(ImageStack(np.zeros((1, 3, 3), np.float32), name=f"img{number}"), name=f"img{number}")
        with patch("pyathina.wave_console._same_values", wraps=wave_console._same_values) as compared:
            for line in ("for _k in range(30):", "    Rename(W(f'img{_k}'), f'scan{_k}')", ""):
                self.run_line(line)
        self.assertLessEqual(compared.call_count, 60)
        self.assertIn("scan29", self.names())

    def test_a_notebook_keeps_its_changes_to_itself(self) -> None:
        names = WavesByName(self.console)
        names.end_cell()
        exec("w1[0] = 99\nRename(w2, 'b')", names)
        names.end_cell()
        self.assertLess(float(self.console.find_wave("w1").full_stack.data.max()), 1.0)
        self.assertIsNotNone(self.console.find_wave("b"))

    def test_datasets_in_a_function(self) -> None:
        for line in ("def f():", "    mkdir n{w2.shape[0]} x{w1.name}", ""):
            self.run_line(line)
        self.assertEqual(self.run_line("f()"), "")
        self.assertEqual([name for name in self.names() if name.endswith("/")], ["n3/", "xw1/"])
        self.run_line("mkdir scan1; cp w1 scan1/cp")
        for line in ("def g():", "    cd scan1", "    double = cp * 2", "    cp * 2", ""):
            self.run_line(line)
        self.assertNotIn("Error", self.run_line("g()"))

    def test_names_with_a_dollar(self) -> None:
        self.run_line("_2 = 'no'")
        self.experiment.add_stack(ImageStack(np.ones((1, 4, 5), np.float32), name="Fe$_2$O"), name="Fe$_2$O")
        self.assertEqual(as_word("Fe$_2$O"), "'Fe$_2$O'")
        self.run_line(f"mv {as_word('Fe$_2$O')} iron")
        self.assertIn("iron", self.names())
        for name in ("it's $5", 'a "b" \'c\'', "{k}", "--x", "a b", "w[1]*"):
            self.run_line(f"mkdir -- {as_word(name)}")
            self.assertIn(f"{name}/", self.names())

    def test_names_from_hdf5_files(self) -> None:
        name = "scan_0012.h5:/entry/data/data"
        self.experiment.add_stack(ImageStack(np.ones((1, 4, 5), np.float32), name=name), name=name)
        self.assertIn(name, self.run_line(f"ls {name}"))
        self.run_line(f"mkdir raw; mv {name} raw")
        self.assertEqual(self.names("raw"), [name])
        self.assertIn(name, self.run_line(f"ls raw/{name}"))
        short = self.console.short_names(self.console.resolve_folder("raw").folder_id)[name.casefold()]
        self.run_line(f"cp raw/{short} again")
        self.assertIn("again", self.names())
        self.run_line(f"rm root:raw:'{name}'")
        self.assertEqual(self.names("raw"), [])

    def test_all_into_a_folder_that_is_among_them(self) -> None:
        self.run_line("mkdir raw other; cp w1 other")
        self.experiment.create_backup(self.console.find_wave("tmp1").item_id)
        self.assertIn("other", self.run_line("cp * raw"))  # left out without -r
        self.assertEqual(self.names("raw"), ["my wave", "tmp1", "tmp2", "w1", "w2"])
        self.run_line("Undo()")
        self.assertIn("tmp1 has a backup", self.run_line("mv * raw"))
        self.assertEqual(self.names("raw"), [])
        self.run_line("mv w* o* raw")
        self.assertEqual(self.names("raw"), ["other/", "w1", "w2"])

    def test_places_with_the_same_names(self) -> None:
        self.run_line("mkdir a a/x x; mv a/x x2")
        self.assertEqual((self.names(), self.names("a")), (["a/", "my wave", "tmp1", "tmp2", "w1", "w2", "x/", "x2/"], []))
        self.run_line("mkdir w1; cp w2 w1/in")
        self.assertIn("w1/ is the folder", self.run_line("rm -r w1"))
        self.run_line("mv w1 gone; rm gone")  # the dataset
        self.assertEqual(self.names("w1"), ["in"])
        self.run_line("rm -rf w1/")
        self.assertNotIn("w1/", self.names())

    def test_a_copied_folder_keeps_its_note(self) -> None:
        self.run_line("mkdir raw raw/in")
        for path, note in (("raw", "of raw"), ("raw/in", "of in")):
            self.experiment.set_folder_note(self.console.resolve_folder(path).folder_id, note)
        self.run_line("cp -r raw kept")
        self.assertEqual([self.console.resolve_folder(path).note for path in ("kept", "kept/in")], ["of raw", "of in"])

    def test_back_to_the_folder_before(self) -> None:
        self.run_line("mkdir raw")
        self.run_line('cd("raw")')
        self.assertEqual(self.run_line("cd -"), "root")
        self.assertEqual(self.run_line("cd -"), "root:raw")
        self.console.set_mode("igor")
        self.run_line("SetDataFolder root:")
        self.console.set_mode("python")
        self.assertEqual(self.run_line("cd -"), "root:raw")
        self.assertIn("empty", self.run_line("mv ../w1 ''"))

    def test_the_question_stays_short(self) -> None:
        self.run_line(" ".join(["mkdir", *(f"d{number}" for number in range(40))]))
        for number in range(40):
            self.run_line(f"cp tmp1 d{number}")
        self.answer = False
        self.run_line("rm -r *")
        self.assertIn("root:d5 and 39 more from the experiment?", self.asked[-1])

    def test_lines_of_a_block(self) -> None:
        for line in ("for k in range(2):", "    mkdir run{k}", "    cd run{k}", "    z = np.arange(k + 2.0)", "    cd ..", ""):
            self.run_line(line)
        self.assertEqual((self.names("run0"), self.names("run1")), (["z"], ["z"]))
        self.run_line("Undo()")
        self.assertNotIn("run0/", self.names())
        for line in ("text = \"\"\"", "ls", "cd raw", "\"\"\""):
            self.run_line(line)
        self.assertEqual(self.run_line("print(text)"), "ls\ncd raw")
        for line in ("cd .; y = np.array([", "1.0, 2.0])"):
            self.run_line(line)
        self.run_line("for k in range(2):")
        self.assertIn("mkdir raw\n", self.run_line("mkdir raw") + "\n")  # as typed, in the error
        command = self.console.find_wave("y").profile.attrs["pyathina_script_operation"]["parameters"]["command"]
        self.assertEqual(command, "cd .; y = np.array([\n1.0, 2.0])")

    def test_the_short_names_are_looked_up_once(self) -> None:
        """For each dataset of the list all were gone through."""
        for number in range(40):
            self.experiment.add_stack(ImageStack(np.zeros((1, 1, 2), np.float32), name=f"XAS {number}"), name=f"XAS {number}")
        with patch.object(self.console, "short_names", wraps=self.console.short_names) as looked:
            self.assertIn("XAS 39  (as XAS_39)", self.run_line("ls"))
        self.assertLessEqual(looked.call_count, 2)


def made(folder: Path, *names: str) -> None:
    for name in names:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text("", encoding="utf-8")


class DeletionTests(unittest.TestCase):
    """What rm would delete, and which texts are asked about before they start.
    They are only read: that a program starts at all is an error here."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name).resolve() / "home"
        made(self.home, "data/a.h5", "data/sub/b.h5", "work/x.txt", "work/my file.txt")
        in_place(self, patch("subprocess.Popen", side_effect=AssertionError("a test started a program")))
        in_place(self, patch.dict(os.environ, {"HOME": str(self.home), "USERPROFILE": str(self.home)}))

    def paths(self, *words: str) -> list[str]:
        found = disk_deletion.deletion([word.replace("~", str(self.home)) for word in words], str(self.home / "work"))
        if disk_deletion.refusal(found):
            return ["refused"]
        return [str(path.relative_to(self.home)) for path in found.paths]

    @POSIX
    def test_the_files_of_an_rm(self) -> None:
        for words, wanted in (
            (("rm", "-r", "../data"), ["data"]), (("rm", "x.txt", "my file.txt"), ["work/x.txt", "work/my file.txt"]), (("rm", "-f", "not there"), []),
            (("rm", "../data"), []), (("rm", "../data", "x.txt"), ["work/x.txt"]), (("rm", "../data", "--recursive"), ["data"]), (("rm", "x.txt", "./x.txt"), ["work/x.txt"]),
            (("rm", "-rf", "~/data/"), ["data"]), (("unlink", "x.txt"), ["work/x.txt"]), (("rm", "--help"), []), (("rm",), []), (("rm", "--", "x.txt"), ["work/x.txt"]),
        ):
            with self.subTest(words):
                self.assertEqual(self.paths(*words), wanted)

    @POSIX
    def test_a_link(self) -> None:
        (self.home / "work" / "link").symlink_to(self.home / "data")
        self.assertEqual(self.paths("rm", "-r", "link"), ["work/link"])
        # With a slash at its end it stands for the folder it leads to.
        found = disk_deletion.deletion(["rm", "-r", "link/"], str(self.home / "work"))
        self.assertEqual((found.paths, found.trash), ([self.home / "data"], False))
        (self.home / "work" / "link").unlink()
        (self.home / "work" / "link").symlink_to(self.home)
        self.assertEqual(self.paths("rm", "-r", "link/"), ["refused"])

    @POSIX
    def test_never_the_home_folder_or_a_disk(self) -> None:
        for words in (("~",), ("~/",), ("..",), ("~/data", "~/work"), ("/",), (str(self.home.parent),), ("x.txt", "~"), ("~/../home",)):
            for start in ("-rf", "-r"):
                with self.subTest(words):
                    self.assertEqual(self.paths("rm", start, *words), ["refused"])
        self.assertEqual(self.paths("rm", "-r", "~/data"), ["data"])  # one of two folders
        self.assertEqual(self.paths("rm", "~/data", "~"), [])  # rm says no to folders without -r
        with patch("os.path.ismount", lambda path: str(path).endswith("home/work/disks/USB")):
            made(self.home / "work" / "disks", "USB/a", "USB/b/c")
            for words in (("disks/USB",), ("disks",), ("disks/USB/a", "disks/USB/b")):
                with self.subTest(words):
                    self.assertEqual(self.paths("rm", "-r", *words), ["refused"])
            self.assertEqual(self.paths("rm", "-r", "disks/USB/b"), ["work/disks/USB/b"])

    def test_how_it_is_said(self) -> None:
        first = "~/data/" if os.name != "nt" else f"{self.home / 'data'}{os.sep}"
        elsewhere = Path(self.home.parent, "x.h5")
        self.assertEqual(disk_deletion.described([self.home / "data", elsewhere]).split("\n"), [f"{first}  (2 files)", str(elsewhere)])
        many = [Path(f"{number}") for number in range(9)]
        self.assertEqual(disk_deletion.described(many).split("\n")[-1], "and 3 more")
        self.assertEqual(disk_deletion.named(many), "0, 1, 2, 3, 4, 5 and 3 more")

    # ................................................ before a command starts
    def test_what_cannot_ask_on_its_way(self) -> None:
        for command in (
            "sudo rm -rf data", "sudo -u name rm x", "nice -n 10 rm -r data", "timeout -k 5 60s rm x", "env -i A=1 rm x", "command rm x", "exec rm x",
            "/bin/rm x", "cd data && /bin/rm x", "if true; then /bin/rm x; fi", "ls | xargs rm", "ls | xargs -0 -n 1 -P 4 rm -f", "ls | xargs -I {} rm {}",
            "find . -name '*.tmp' -delete", "find . -exec rm -f {} +", "find . -exec echo {} \\; -delete", "find . \\\n  -delete", 'bash -lc "cd data; rm *"',
            "sh -c 'rm x'", 'echo "rm -r data" | sh', "bash <<EOF\nrm x\nEOF", 'ssh host "rm x"', "ssh host rm x", "git clean -fd", "git -C a clean -fdx",
            "rsync -a --delete a/ b/", "rsync -a --remove-source-files a/ b/",
            "find -E . -regex '.*\\.(tmp|bak)' -delete", "find $(ls | grep old) -delete", "bash -c 'find . -delete'", "ssh host 'cd a; git clean -fdx'",
            "ls | xargs --max-args=1 rm", "sudo --user=root rm x", "sudo -- rm x", "sudo \\rm x", "bash -eo pipefail -c 'rm x'", "ssh host <<EOF\nrm -r *\nEOF",
            "fd -e tmp -x rm", "gfind . -delete", "sudo RM x",
        ):
            with self.subTest(command):
                self.assertTrue(disk_deletion.unseen(command))

    def test_what_starts_without_a_question(self) -> None:
        for command in (
            "rm -r data", "for f in *; do rm $f; done",  # (these ask on their way)
            "ls -l", "grep -r rm .", "echo 'rm -r data'", "ls | xargs grep rm", "ls | xargs -n1 echo rm", "find . -name rm", "find . -name '*.txt' -exec grep rm {} \\;",
            "git clean -nd", "git commit -m clean", "git commit -m 'sudo rm'", "git checkout -b clean", "git rm x", "rsync -av a/ b/", "rsync -avn --delete a/ b/",
            "rsync -a --delay-updates a/ b/", "docker run --rm x", "bash -c 'docker run --rm x'", "find . -name 'a|b' -print", "command -v rm", "env | grep rm", "# find . -delete", "cat <<EOF > clean.sh\nrm -r data\nEOF",
        ):
            with self.subTest(command):
                self.assertEqual(disk_deletion.unseen(command), [])

    def test_the_lines_that_are_shown(self) -> None:
        script = "cd data\nfind . -name '*.tmp' \\\n  -delete\n# sudo rm x\nls\nsudo rm y"
        self.assertEqual(disk_deletion.unseen(script), ["find . -name '*.tmp'    -delete", "sudo rm y"])
        self.assertEqual(disk_deletion.unseen("ls\nrm x\necho rm", guarded=False), ["rm x"])

    def test_any_text_is_read_soon_and_without_an_error(self) -> None:
        words = "rm find -delete xargs -I {} sudo -n 1 sh -c \" ' ; && | git clean rsync --delete -exec \\ /bin/rm a b=1 ( ) ` << EOF env # time ssh del /s %x%".split(" ")
        rng = np.random.default_rng(3)
        started = time.monotonic()
        for _ in range(1500):
            text = " ".join(rng.choice([*words, "\n"], int(rng.integers(1, 40))))
            for shell in ("sh", "cmd", "powershell"):
                disk_deletion.unseen(text, shell=shell, guarded=False)
            disk_deletion.windows_deletion(text)
        for text in ("git " + "-C " * 300 + "x", "ssh " * 2000, "find " + "$(a) " * 2000, "xargs " + "-n 1 " * 3000 + "echo", "'\"" * 9000, "find . " + "-name x " * 3000, "sudo " + " " * 9000, "a/" * 9000):
            disk_deletion.unseen(text)
        self.assertLess(time.monotonic() - started, 10.0)

    def test_on_windows(self) -> None:
        here = self.home / "data"
        made(here, "c.h5", "note")
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(here)

        def paths(command: str) -> list[str] | None:
            found = disk_deletion.windows_deletion(command)
            if found is None:
                return None
            return ["refused"] if disk_deletion.refusal(found) else [str(Path(os.path.realpath(path)).relative_to(self.home)) for path in found.paths]

        data, inside = "data", lambda *names: [os.path.join("data", name) for name in names]
        for command, wanted in (
            (f'rd /s /q "{here}"', [data]), ("rd/s/q sub", inside("sub")), ("rd sub", []), ("del a.h5", inside("a.h5")), ("@del /q *.h5", None),
            ("DEL *.*", inside("a.h5", "c.h5", "note")), ("del a.h5,c.h5", inside("a.h5", "c.h5")), ("del sub", inside("sub")), ("rmdir /s /q %USERPROFILE%", ["refused"]), ("del nothing", []),
            ("del /s *.h5", None), ("del a.h5 & dir", None), ("dir", None), ("if exist sub rd /s sub", None),
        ):
            with self.subTest(command):
                self.assertEqual(paths(command), wanted)
        for command, asks in (
            ("del /s *.h5", True), ("del a.h5 & dir", True), ("if exist sub rd /s /q sub", True), ("for /d %d in (r*) do rd /s /q %d", True), ('cmd /c "rd /s data"', True),
            ('powershell -Command "Remove-Item -Recurse data"', True), ('powershell -c "gci *.tmp | Remove-Item"', True), ("robocopy a b /MIR", True),
            ("del /q *.h5", True), ("robocopy a b", False), ("dir", False), ("copy del.txt x", False), ("rem del x", False), ("git branch model", False),
        ):
            with self.subTest(command):
                self.assertEqual(bool(disk_deletion.unseen(command, shell="cmd", guarded=False)), asks)
        self.assertEqual(disk_deletion.unseen("ls\nRemove-Item data", shell="powershell", guarded=False), ["Remove-Item data"])


@NEEDS
class InTheConsoleTests(_Console):
    def setUp(self) -> None:
        _Process.ran = self.ran = []
        super().setUp()
        in_place(self, patch("subprocess.Popen", _Process))
        in_place(self, patch.dict(os.environ, {"HOME": str(self.folder / "home"), "USERPROFILE": str(self.folder / "home")}))

    def where(self) -> str:
        """The data folder in the prompt."""
        return self.text().rstrip().rpartition("\n")[2].partition(" In [")[0]

    def test_the_prompt_says_where_one_is(self) -> None:
        self.run_cell("mkdir raw\ncd raw")
        self.assertEqual(self.where(), "root:raw")
        self.run_cell("cd ..")
        self.assertEqual(self.where(), "root")
        self.pane.input_buffer = "x = 1"
        self.experiment.set_current_folder(self.experiment.folders(self.experiment.root_folder_id)[0].folder_id)
        self.window.follow_folder()  # changed in the Data Browser
        self.assertEqual((self.where(), self.pane.input_buffer), ("root:raw", "x = 1"))

    def test_copied_without_the_prompt_and_pasted_with_it(self) -> None:
        self.run_cell("mkdir 'my In [2] data'\ncd 'my In [2] data'")
        self.run_cell("x = 1\nmkdir {x}")
        self.assertIn("my In [2] data In [2]: x = 1\n", self.text().replace("\u2029", "\n"))
        self.pane._control.selectAll()
        self.pane.copy()
        copied = QApplication.clipboard().text().replace("\u2029", "\n")
        self.assertIn("\nx = 1\nmkdir {x}\n", copied)
        self.assertNotIn("In [1]:", copied)
        self.run_cell("root:raw In [3]: y = 5\n            ...: z = y + 1\n            ...: mkdir pasted")
        self.assertEqual(self.pane.shell.console.locals["z"], 6)
        self.assertIn("pasted/", self.run_cell("ls"))

    def test_a_long_folder_name_is_shortened_in_the_prompt(self) -> None:
        self.run_cell("mkdir " + "a" * 40 + "\ncd " + "a" * 40)
        self.assertEqual(self.where(), "root:…" + "a" * 26)

    def test_a_cell_stops_at_a_folder_that_is_not_there(self) -> None:
        self.assertEqual(self.run_cell("cd nowhere\nrm w*"), "cd: there is no data folder nowhere.")
        self.assertEqual(self.names(), ["w1", "w2"])

    def test_among_ipythons_own(self) -> None:
        self.run_cell("for k in range(2):\n    mkdir run{k}")
        self.assertEqual(self.run_cell("ls run*").split(), ["run0/", "run1/"])
        self.assertIn("Wall time", self.run_cell("%%time\nmkdir timed"))
        self.run_cell("def make(name):\n    mkdir {name}\nmake('made')")
        self.assertIn("made/", self.run_cell("ls"))
        self.run_cell("Undo()")
        self.assertNotIn("made/", self.run_cell("ls"))
        self.assertEqual((os.listdir("."), self.ran), ([], []))  # nothing on the disk

    def test_tab_and_help(self) -> None:
        self.run_cell("mkdir raw 'my folder'")
        for typed, first in (("cd r", "cd raw:"), ("mkd", "mkdir"), ("rm w", "rm w1"), ("cd m", "cd 'my folder':"), ("rmd", "rmdir")):
            with self.subTest(typed):
                self.pane.input_buffer = ""
                QTest.keyClicks(self.pane._control, typed)
                QTest.keyClick(self.pane._control, Qt.Key.Key_Tab)
                self.assertEqual(self.pane.input_buffer, first)
        self.pane.input_buffer = ""
        self.assertTrue(self.pane.shell.hint("rm -r ra")[0].startswith("rm [-r]"))
        self.run_cell('mkdir "Bob\'s data"')
        self.assertEqual(self.completed("cd B"), 'cd "Bob\'s data":')
        self.assertEqual(self.completed("cd 'my"), "cd 'my folder':")
        self.assertEqual(self.completed("ls root:'my f"), "ls root:'my folder':")
        self.run_cell("cp = w1 * 1.0")
        self.assertEqual([self.completed(line) for line in ("cp - np.mea", "cp * Smoo", "cp w")], ["cp - np.mean", "cp * Smooth", "cp w1"])
        self.assertEqual([self.completed(line) for line in ("cd raw; rm w", "cd raw; w1.mea", "ls; mkd")], ["cd raw; rm w1", "cd raw; w1.mean", "ls; mkdir"])
        self.assertEqual(self.completed("timeit w1.mea"), "timeit w1.mean")
        self.assertTrue(self.pane.shell.hint("cd raw; rm w")[0].startswith("rm ["))
        for line in ("cp - w1", "cp / Smooth(w1, "):
            self.assertFalse((self.pane.shell.hint(line) or ("",))[0].startswith("cp ["))

    def completed(self, typed: str) -> str:
        """The line after one Tab."""
        self.pane.input_buffer = ""
        QTest.keyClicks(self.pane._control, typed)
        QTest.keyClick(self.pane._control, Qt.Key.Key_Tab)
        line, self.pane.input_buffer = self.pane.input_buffer, ""
        return line

    def test_undo_of_typing_leaves_the_prompt(self) -> None:
        self.run_cell("mkdir raw")
        QTest.keyClicks(self.pane._control, "print(5)")
        self.experiment.set_current_folder(self.experiment.folders(self.experiment.root_folder_id)[0].folder_id)
        self.window.follow_folder()
        for _ in range(3):
            self.pane._control.undo()
        self.assertEqual((self.where(), self.pane.input_buffer), ("root:raw", "print(5)"))

    def test_a_loop_that_changes_and_copies(self) -> None:
        self.run_cell("for k in range(3):\n    w1[k] = 0\n    cp w1 step{k}")
        layers = {item.name: [bool(layer.any()) for layer in item.full_stack.data] for item in self.experiment.items()}
        self.assertEqual([layers[f"step{k}"] for k in range(3)], [[False, True, True], [False, False, True], [False, False, False]])
        self.run_cell("Undo()")
        self.assertEqual(self.names(), ["w1", "w2"])
        self.assertTrue(all(layer.any() for layer in self.experiment.items()[0].full_stack.data))

    # ....................................... what cannot ask on its way
    def test_find_and_the_like_ask_before_they_start(self) -> None:
        script = "cd data\nfind . -name '*.tmp' -delete\necho done"
        with answers("Cancel") as asked:
            self.assertEqual(self.run_cell("!find data -delete\nprint('and on')"), "The command was not run.")
            self.assertEqual(self.run_cell(f"%%bash\n{script}"), "The command was not run.")
        self.assertEqual((self.ran, len(asked)), ([], 2))
        self.assertIn("find . -name '*.tmp' -delete", asked[1])
        self.assertNotIn("echo done", asked[1])
        with answers("Run") as asked:
            self.run_cell("!find data -delete")
            self.run_cell("!echo rm")
        self.assertEqual((len(asked), self.ran[0], self.ran[1].endswith("echo rm")), (1, "find data -delete", True))

    def test_ipythons_script_cells(self) -> None:
        given = []
        in_place(self, patch.object(self.pane.shell, "_own_script", lambda line, cell: given.append((line, cell))))
        with answers("Cancel") as asked:
            for line in ("bash", "--bg bash", "env bash -x"):
                self.assertEqual(self.run_cell(f"%%script {line}\nrm -r data"), "The command was not run.")
        with answers("Run") as again:
            self.run_cell("%%script bash\nrm -r data")
            self.run_cell("%%script python3\nrm = 1")
        self.assertEqual((given, len(asked), len(again)), ([("bash", "rm -r data\n"), ("python3", "rm = 1\n")], 3, 1))

    def test_on_windows(self) -> None:
        made(self.folder, "data/a.h5", "data/sub/b.h5", "x.txt", "home/kept")
        moved: list[str] = []
        in_place(self, patch.object(disk_deletion, "WINDOWS", True))
        in_place(self, patch("pyathina.ipython_shell.QFile.moveToTrash", lambda path: (moved.append(path), os.replace(path, f"{path}.moved"), (True, ""))[2]))
        with answers("Cancel") as asked:
            self.assertEqual(self.run_cell("!rd /s /q data"), "Nothing was deleted.")
            self.assertEqual(self.run_cell("!cd data & del /q *.*"), "The command was not run.")
        self.assertIn("(2 files)", asked[0])
        with answers("Move to Trash"):
            self.assertEqual(self.run_cell("!del x.txt"), "Moved to the Trash: x.txt")
        self.assertEqual((self.ran, [Path(path).name for path in moved]), ([], ["x.txt"]))
        with answers("Delete") as asked:
            self.run_cell("!rd /s /q data")
            self.assertIn("use a terminal", self.run_cell(f'!rd /s /q "{self.folder / "home"}"'))
            self.run_cell("!del nothing.txt")
        self.assertEqual((self.ran, len(asked)), (["rd /s /q data", "del nothing.txt"], 1))


@contextlib.contextmanager
def answers(*buttons: str, same: bool = False):
    """The questions are answered with ``buttons``, one after another, and the
    last one from then on. Gives their texts. ``same``: for all that follow."""
    asked: list[str] = []

    def exec_(box) -> int:
        button = buttons[min(len(asked), len(buttons) - 1)]
        asked.append(f"{box.text()}\n{box.informativeText()}")
        if box.defaultButton().text().replace("&", "") != "Cancel":
            raise AssertionError("Cancel has to be the answer of the Return key")
        if box.checkBox() is not None:
            box.checkBox().setChecked(same)
        next(one for one in box.buttons() if one.text().replace("&", "") == button).click()
        return 0

    with patch.object(QMessageBox, "exec", exec_):
        yield asked


def only_a_recorder(test: unittest.TestCase, folder: Path) -> Path:
    """From here on programs find no ``rm`` but a script that writes down the
    folder it is in and its words, in the file that is given back. (Never with
    ``bash -l``: a login shell sets PATH anew, and finds the real one.)"""
    programs, record = folder / "programs", folder / "record"
    programs.mkdir()
    for name in ("sh", "bash", "zsh", "dash", "mkdir", "rmdir", "sleep", "ls", "cat"):
        if shutil.which(name):
            (programs / name).symlink_to(shutil.which(name))
    for name in ("rm", "unlink"):
        (programs / name).write_text(
            f'#!/bin/sh\nline=$(printf "%s|" "$PWD" {name} "$@")\nprintf "%s\\n" "$line" >> "{record}"\n', encoding="utf-8"
        )  # (in one piece: several may write at once)
        (programs / name).chmod(0o755)
    record.write_text("", encoding="utf-8")
    in_place(test, patch.dict(os.environ, {"PATH": str(programs)}))
    test.assertEqual(shutil.which("rm"), str(programs / "rm"))
    return record


@NEEDS
@POSIX
class TheShellAsksTests(_Console):
    """With real shells, and the recorder instead of rm."""

    def setUp(self) -> None:
        super().setUp()
        self.folder = self.folder.resolve()
        self.home = self.folder / "home"
        self.work = self.home / "work"
        made(self.work, "a.txt", "b.txt", "data/x.h5", "data/sub/y.h5", "my dir/z.h5")
        made(self.home, "kept.txt")
        self.record = only_a_recorder(self, self.folder)
        in_place(self, patch.dict(os.environ, {"HOME": str(self.home)}))
        os.chdir(self.work)
        self.moved: list[str] = []

    def trash(self, path: str) -> tuple[bool, str]:
        """Instead of the Trash: beside the folder."""
        os.replace(path, self.folder / f"moved{len(self.moved)}")
        self.moved.append(str(Path(path).relative_to(self.home)))
        return True, ""

    def ran(self) -> list[str]:
        """The calls that would have deleted, since the last look."""
        lines = [line.replace(str(self.home), "~").rstrip("|") for line in self.record.read_text(encoding="utf-8").splitlines()]
        self.record.write_text("", encoding="utf-8")
        return lines

    def test_it_asks_with_the_files_as_the_shell_has_them(self) -> None:
        for shell in ("sh", "bash", "zsh", "dash"):
            if shutil.which(shell) is None:
                continue
            for script, files, calls in (
                ("rm -r data", ["~/work/data/  (2 files)"], ["~/work|rm|-r|data"]),
                ("cd dta; rm -r *", ["~/work/a.txt", "~/work/b.txt", "~/work/data/  (2 files)", "~/work/my dir/  (1 file)"], ["~/work|rm|-r|a.txt|b.txt|data|my dir"]),
                ("(cd data && ls) && rm a.txt", ["~/work/a.txt"], ["~/work|rm|a.txt"]),
                ("cd data; ls; cd - > /dev/null; rm b.txt", ["~/work/b.txt"], ["~/work|rm|b.txt"]),
                ("# don't\nrm a.txt", ["~/work/a.txt"], ["~/work|rm|a.txt"]),
                ("cd data && \\\n  rm -rf *", ["~/work/data/sub/  (1 file)", "~/work/data/x.h5"], ["~/work/data|rm|-rf|sub|x.h5"]),
                ("rm `echo a.txt`>/dev/null", ["~/work/a.txt"], ["~/work|rm|a.txt"]),
                ("run=my; rm -r \"$run dir\"", ["~/work/my dir/  (1 file)"], ["~/work|rm|-r|my dir"]),
                ("R=rm; $R [!b]*.txt", ["~/work/a.txt"], ["~/work|rm|a.txt"]),
                ("unlink a.txt 2>/dev/null", ["~/work/a.txt"], ["~/work|unlink|a.txt"]),
            ):
                with self.subTest(shell=shell, script=script), answers("Delete") as asked:
                    self.run_cell(f"%%{shell}\n{script}" if shell != "dash" else "!dash -c 'exit'")
                    if shell == "dash":  # (no cell of its own)
                        with patch.object(disk_deletion, "unseen", lambda *_a, **_k: []):
                            ipython_shell.run_command(["dash"], self.pane, text=script)
                    self.assertEqual([text.split("\n\n")[0].split("\n")[1:] for text in asked], [files])
                    self.assertEqual(self.ran(), calls)

    def test_a_line(self) -> None:
        with answers("Delete") as asked:
            self.assertEqual(self.run_cell("!rm -r data"), "")
            self.assertEqual(self.run_cell("%rm a.txt"), "")
            self.assertEqual(self.run_cell("said = !rm b.txt; echo on\nsaid"), "Out[3]: ['on']")
        self.assertEqual(self.ran(), ["~/work|rm|-r|data", "~/work|rm|a.txt", "~/work|rm|b.txt"])
        self.assertEqual(len(asked), 3)
        self.assertIn("The command: rm -r data\n", asked[0])

    def test_cancel_ends_the_command(self) -> None:
        with answers("Cancel") as asked:
            self.assertEqual(self.run_cell("!rm -r data\nprint('and on')"), "Nothing was deleted.")
            self.assertEqual(
                self.run_cell("!echo before; rm -r data; echo after"), "before\nNot deleted: data. The command was ended there."
            )
            self.run_cell("!rm a.txt; mkdir went_on")
            QTest.qWait(300)
        self.assertEqual((self.ran(), len(asked), Path("went_on").exists()), ([], 3, False))

    def test_the_progress_window_steps_aside(self) -> None:
        shown: list[bool] = []

        def progress() -> bool:
            return any(isinstance(one, QProgressDialog) and one.isVisible() for one in QApplication.topLevelWidgets())

        def exec_(box) -> int:
            shown.append(progress())
            next(one for one in box.buttons() if one.text() == "Delete").click()
            QTimer.singleShot(700, lambda: shown.append(progress()))
            return 0

        QTimer.singleShot(700, lambda: shown.append(progress()))
        with patch.object(QMessageBox, "exec", exec_):
            self.assertEqual(self.run_cell("!sleep 1.2; rm a.txt; sleep 1.2; echo end"), "end")
        self.assertEqual((shown, self.ran()), ([True, False, True], ["~/work|rm|a.txt"]))

    def test_the_trash_instead(self) -> None:
        with answers("Move to Trash"), patch("pyathina.ipython_shell.QFile.moveToTrash", self.trash):
            self.assertEqual(self.run_cell("!rm -r data data/sub; mkdir data; ls"), "a.txt\nb.txt\ndata\nmy dir\nMoved to the Trash: data")
        self.assertEqual((self.ran(), self.moved), ([], ["work/data"]))
        with answers("Move to Trash"), patch("pyathina.ipython_shell.QFile.moveToTrash", return_value=(False, "")):
            self.assertIn("still there: a.txt", self.run_cell("!rm a.txt"))
        self.assertEqual(self.ran(), [])

    def test_many_in_one_command(self) -> None:
        loop = "!for f in a.txt b.txt data 'my dir'; do rm -r \"$f\"; done"
        with answers("Delete") as asked:
            self.run_cell(loop)
        self.assertEqual((len(asked), len(self.ran())), (4, 4))
        with answers("Delete", same=True) as asked:  # said at the second question, for the rest
            self.run_cell(loop)
        self.assertEqual((len(asked), len(self.ran())), (2, 4))
        with answers("Delete", same=True):
            self.assertIn("use a terminal", self.run_cell(f"{loop}; rm -r ~"))
        self.assertEqual(len(self.ran()), 4)  # but the home folder stays in any case

    def test_the_home_folder_is_refused(self) -> None:
        with answers("Delete") as asked:
            for cell in ("!rm -rf ~", "%%bash\ncd ~\nrm -r *", "!cd $nothing; cd; rm -r ${HOME}/", "!rm -rf ~/work/.."):
                with self.subTest(cell):
                    self.assertIn("use a terminal", self.run_cell(cell))
        self.assertEqual((asked, self.ran()), ([], []))

    def test_nothing_to_ask(self) -> None:
        with answers("Cancel") as asked:
            self.run_cell("!rm -f nothing; rm data")
            self.assertEqual(self.run_cell("!echo rm"), "rm")
        self.assertEqual((asked, self.ran()), ([], ["~/work|rm|-f|nothing", "~/work|rm|data"]))

    def test_without_athina_nothing_is_deleted(self) -> None:
        """A part of the command that runs on when the command has ended."""
        with answers("Delete") as asked:
            self.run_cell("!(sleep 0.3; rm a.txt) > /dev/null 2>&1 & echo started")
            QTest.qWait(700)
        self.assertEqual((asked, self.ran()), ([], []))

    def test_when_the_shell_reads_on_after_an_error(self) -> None:
        """zsh does, and lost the functions with its first command."""
        if shutil.which("zsh") is None:
            self.skipTest("no zsh")
        (self.home / ".zshenv").write_text("alias rm='rm -i'\n", encoding="utf-8")
        with answers("Delete") as asked:
            for cell in ("%%zsh\necho )\nrm -r data", "%%zsh\nfor f in a; do echo ) }; done\nrm a.txt", "%%zsh\nrm b.txt"):
                self.run_cell(cell)
        self.assertEqual((len(asked), len(self.ran())), (3, 3))

    def test_parts_in_the_background(self) -> None:
        for shell in ("sh", "bash", "zsh"):
            if shutil.which(shell) is None:
                continue
            with self.subTest(shell), answers("Delete") as asked:
                self.run_cell(f"%%{shell}\nrm -r data &\nrm a.txt &\n{{ rm b.txt; }} &\nwait\nrm 'my dir'/z.h5")
                self.assertEqual((len(asked), sorted(self.ran())), (4, ["~/work|rm|-r|data", "~/work|rm|a.txt", "~/work|rm|b.txt", "~/work|rm|my dir/z.h5"]))

    def test_whatever_the_script_does_to_its_shell(self) -> None:
        for script in (
            "PATH=/nowhere\nrm a.txt", "set -eu\nset -f\nset -C\nrm a.txt", "IFS=,\nrm a.txt", "unset HOME\nrm a.txt", "exec 2>/dev/null\nrm a.txt",
        ):
            for shell in ("sh", "bash", "zsh"):
                if shutil.which(shell) is not None:
                    with self.subTest(shell=shell, script=script), answers("Delete") as asked:
                        started = time.monotonic()
                        self.run_cell(f"%%{shell}\n{script}")
                        self.assertEqual((len(asked), len(self.ran())), (1, 0 if "PATH" in script else 1))
                        self.assertLess(time.monotonic() - started, 5.0)

    def test_an_answer_is_for_its_own_question(self) -> None:
        """TMOUT ends each read after a second."""
        def exec_(box) -> int:
            asked.append(box.informativeText())
            QTest.qWait(1300)
            next(one for one in box.buttons() if one.text().replace("&", "") == ("Delete" if len(asked) == 1 else "Cancel")).click()
            return 0

        asked: list[str] = []
        with patch.object(QMessageBox, "exec", exec_):
            self.assertIn("Not deleted: b.txt", self.run_cell("%%bash\nexport TMOUT=1\nrm a.txt\nrm b.txt"))
        self.assertEqual((len(asked), self.ran()), (2, ["~/work|rm|a.txt"]))

    def test_a_folder_that_is_gone(self) -> None:
        made(self.folder, "a.txt")
        with answers("Delete") as asked:
            self.run_cell("!mkdir gone; cd gone; rmdir ../gone; rm a.txt")
        self.assertEqual(asked, [])

    def test_errors_show_what_was_typed(self) -> None:
        for cell in ("!rm data (1).h5", "%%bash\nrm data (1).h5", "%%sh\nls\nrm data (1).h5"):
            with self.subTest(cell):
                said = self.run_cell(cell)
                self.assertIn("rror", said)
                self.assertNotIn("_athina", said)
                if "bash" in cell:  # (the sh of Debian and Ubuntu does not show the line)
                    self.assertIn("rm data (1).h5", said)

    def test_a_loop_of_python(self) -> None:
        loop = "for name in ('a.txt', 'b.txt', 'data'):\n    !rm -r {name}"
        with answers("Delete", same=True) as asked:
            self.run_cell(loop)
        self.assertEqual((len(asked), len(self.ran())), (2, 3))
        with answers("Delete") as asked:  # a new cell asks anew
            self.run_cell(loop)
        self.assertEqual((len(asked), len(self.ran())), (3, 3))
        with answers("Delete", same=True) as asked:  # and so does what runs after the cell
            self.run_cell(f"{loop}\nfrom PyQt6.QtCore import QTimer\nshell = get_ipython()\nQTimer.singleShot(200, lambda: shell.system('rm -r data'))")
            QTest.qWait(600)
        self.assertEqual((len(asked), len(self.ran())), (3, 4))

    def test_a_link_is_not_offered_the_trash(self) -> None:
        Path("link").symlink_to(self.work / "data")
        found = disk_deletion.deletion(["rm", "link"], str(self.work))
        self.assertEqual((found.paths, found.trash), ([self.work / "link"], False))

    def test_in_an_except_block_it_is_printed_once(self) -> None:
        self.assertEqual(self.run_cell("try:\n    1 / 0\nexcept ZeroDivisionError:\n    !echo once\n    said = !echo kept"), "once")

    def test_in_capital_letters(self) -> None:
        if not (self.folder / "programs" / "RM").exists():
            self.skipTest("a disk that tells RM from rm")
        with answers("Delete") as asked:
            self.run_cell("!RM -R data; Rm a.txt")
        self.assertEqual((len(asked), len(self.ran())), (2, 2))

    def test_no_folder_is_left_behind(self) -> None:
        with answers("Delete", "Cancel"), patch.object(tempfile, "tempdir", str(self.folder)):
            self.run_cell("!rm a.txt")
            self.run_cell("!rm a.txt")
        self.assertEqual([name for name in os.listdir(self.folder) if name.startswith("athina_")], [])


@NEEDS
class InAthinaTests(MainWindowTestCase):
    def test_removing_a_folder_closes_its_windows_and_undo_brings_it_back(self) -> None:
        window = self.window
        window.show()
        item_id = window.add_stack_to_experiment(ImageStack(np.ones((2, 6, 6)), name="img"))
        window.display_experiment_item(item_id)
        window.show_python_console()
        console = window.python_console_window
        console.set_mode("python")

        def cell(text: str) -> None:
            number = console.ipython.shell.execution_count
            console.ipython.execute(text)
            self.assertTrue(self._wait_until(lambda: console.ipython.shell.execution_count > number and not console.ipython._executing))

        cell("mkdir raw\nmv img raw")
        self.assertEqual(window.experiment.folder_path(window.experiment.get(item_id).parent_id), "root/raw")
        self.assertIn(item_id, window.stack_display_windows)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes) as asked:
            cell("rm -r raw")
        self.assertIn("root:raw", asked.call_args.args[2])
        self.assertTrue(self._wait_until(lambda: item_id not in window.stack_display_windows))
        cell("Undo()")
        self.assertIsNotNone(window.experiment.get(item_id))

    def test_a_new_name_is_shown_everywhere(self) -> None:
        """By mv, Rename() and Undo() as by the Data Browser."""
        window = self.window
        window.show()
        image = window.add_stack_to_experiment(ImageStack(np.ones((1, 20, 20)), name="img"))
        window.display_experiment_item(image)
        window.show_data_editor(image)
        profile = xr.DataArray(np.arange(5.0), dims=("d",), coords={"d": np.arange(5.0)})
        profile.attrs[ANALYSIS_METADATA_KEY] = {
            "kind": "line_profile", "source": {"item_id": image, "name": "img", "layer": 0},
            "geometry": {"kind": "line", "points": [[1.0, 1.0], [10.0, 10.0]]}, "annotation": {"id": "x1", "label": "edge", "color": "#ff0000"},
        }
        saved = window.experiment.add_profile(profile, name="edge", kind="line profile")
        window._refresh_browser()
        console = window._console_window().console

        def shown() -> tuple[str, str, str]:
            label = get_analysis_metadata(saved)["annotation"]["label"]
            return label, window.stack_display_windows[image].windowTitle(), window._tool_windows_for_item(image)[0].windowTitle()

        for lines, names in (
            ("mkdir raw; mv edge raw/border; mv img picture", ("border", "picture")), ("Undo()", ("edge", "img")),
            ("Rename(edge, 'rim'); Rename(img, 'photo')", ("rim", "photo")), ("Undo()", ("edge", "img")),
        ):
            with self.subTest(lines):
                console.push(lines)
                self.assertTrue(self._wait_until(lambda: shown()[0] == names[0]))
                label, title, editor = shown()
                self.assertEqual((label, title), names)
                self.assertIn(names[1], editor)


if __name__ == "__main__":
    unittest.main()
