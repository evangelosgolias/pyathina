"""Ninth hunt, BD: lines of the Igor console that no test ran."""

from __future__ import annotations

import os
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr

from pyathina import igor_runtime
from tests.test_wave_console import _ConsoleCase


class IgorConsoleTests(_ConsoleCase):
    mode = "igor"

    def values(self, name: str) -> list:
        return self.wave(name).tolist()

    # ------------------------------------------------- lists of values
    def test_a_list_before_the_start_of_a_wave_is_refused(self) -> None:
        # numpy counts -1 from the end: the last point was overwritten.
        self.run_lines("Make/O/D/N=5 w=p", "Make/O/D/N=(4,3) im=p+10*q", "SetScale/P x,100,1,im")
        for line, name, point in (
            ("w[-1] = {99}", "w", "-1, 5"), ("im[][-1] = {-1,-2,-3,-4}", "im", "-1, 3"),
            ("im(98)[0] = {55}", "im", "-2, 4"), ("w[NaN] = {1}", "w", "nan, 5"),
        ):
            with self.subTest(line=line):
                self.assertIn(
                    f"index out of range for wave '{name}' (point {point} points)", self.run_lines(line)
                )
        self.assertIn("increment must be positive", self.run_lines("w[0,4;0] = {1,2}"))
        self.assertEqual(self.values("w"), [0, 1, 2, 3, 4])
        self.assertEqual(self.values("im")[0], [[0, 1, 2, 3], [10, 11, 12, 13], [20, 21, 22, 23]])

    def test_a_list_starts_at_the_nearest_point_and_still_adds_points(self) -> None:
        self.run_lines("Make/O/D/N=5 w=p", "w[1.7] = {50}")
        self.assertEqual(self.values("w"), [0, 1, 50, 3, 4])  # as w[1.7] = 50
        self.run_lines("w[5] = {5,6}", "w[0,4;2] = {-1,-2,-3}")
        self.assertEqual(self.values("w"), [-1, 1, -2, 3, -3, 5, 6])

    def test_a_list_cannot_make_a_wave_larger_than_the_memory(self) -> None:
        self.run_lines("Make/O/D/N=5 w=p")
        with mock.patch.object(igor_runtime, "physical_memory", return_value=2**20):
            # 1e5 points of 8 bytes and their scaling: over half of 1 MB.
            self.assertIn("does not fit in memory", self.run_lines("w[1e5] = {1}"))
        self.assertEqual(self.values("w"), [0, 1, 2, 3, 4])

    # ------------------------------------------------------- MakeIndex
    def test_makeindex_keeps_every_point_number_and_the_waves_precision(self) -> None:
        # Single precision holds whole numbers up to 2^24: with half precision
        # (up to 2^11 = 2048) the same happens in a small wave.
        self.run_lines("Make/O/D/N=3000 key=p, double", "Make/O/N=3 key3={3,1,2}")
        self.experiment.add_profile(
            xr.DataArray(np.zeros(3000, dtype=np.float16), dims="x"), name="half", kind="Igor wave"
        )
        for index_name, dtype in (("double", np.float64), ("half", np.float32), ("fresh", np.float32)):
            with self.subTest(index_name=index_name):
                self.run_lines(f"MakeIndex key, {index_name}")
                self.assertEqual(self.wave(index_name).dtype, dtype)
                self.assertEqual(self.values(index_name), list(range(3000)))
        self.run_lines("MakeIndex/R key3, order")
        self.assertEqual(self.values("order"), [0, 2, 1])

    # ------------------------------------------- one name for one object
    def test_rename_and_movewave_refuse_the_name_of_a_variable(self) -> None:
        self.run_lines("Make/O/D/N=2 mon=2", "Variable i0=5", "NewDataFolder sub", "Make/O/N=2 :sub:i0=7")
        for line in ("Rename mon, i0", "MoveWave mon, I0", "MoveWave :sub:i0, root:"):
            with self.subTest(line=line):
                self.assertIn("is a variable; a wave cannot have the same name", self.run_lines(line))
        self.assertEqual(self.values("mon"), [2, 2])
        # In another data folder the variable does not hide it.
        self.assertEqual(self.run_lines("MoveWave mon, :sub:mon2", "Rename :sub:mon2, mon"), "")
        self.assertEqual(self.item("mon").parent_id, self.item("i0").parent_id)

    def test_rename_refuses_a_variable_the_name_of_a_wave_or_of_athina(self) -> None:
        self.run_lines("Make/O/N=2 counts=100", "Variable k9=1.5", 'String s1="text"')
        self.assertIn("'counts' is a wave", self.run_lines("Rename k9, counts"))
        self.assertIn("'np' is an athina name", self.run_lines("Rename s1, np"))
        self.assertIn("already exists", self.run_lines("Rename k9, s1"))
        self.assertEqual(self.printed("Print k9, s1, counts[0]"), ["1.5  text  100"])
        self.assertEqual(self.printed("Rename k9, k10", "Print k10, exists(\"k9\")"), ["1.5  0"])

    # ------------------------------------------------------------ Undo
    def names(self) -> list[str]:
        folder = self.experiment.folder_path
        return [f"{folder(item.parent_id)}:{item.name}" for item in self.experiment.items()]

    def test_undo_puts_waves_back_in_their_places(self) -> None:
        self.run_lines("KillWaves/A", "Make/O/N=2 e700=700, e701=701, e702=702")
        self.run_lines("KillWaves e700", "Undo", "KillWaves e702, e700", "Undo", "KillWaves/A", "Undo")
        self.assertEqual(self.printed('Print WaveList("e*",";","")'), ["e700;e701;e702;"])
        self.run_lines('Concatenate/O WaveList("e*",";",""), stk')
        self.assertEqual(self.wave("stk")[0].tolist(), [[700, 700], [701, 701], [702, 702]])
        # The one before it is gone meanwhile, and another came: after the
        # one before that.
        self.run_lines("KillWaves stk", "KillWaves e702")
        self.session.remove("e701")
        self.session.add(np.zeros(2), name="new")
        self.run_lines("Undo")
        self.assertEqual(self.names(), ["root:e700", "root:e702", "root:new"])

    def test_undo_puts_a_dataset_back_before_its_backup(self) -> None:
        self.experiment.create_backup(self.w1.item_id)
        self.experiment.create_backup(self.ones.item_id)
        before = self.names()
        self.run_lines("KillWaves w1", "Undo", "KillWaves 'source [bin]', w1", "Undo")
        self.assertEqual(self.names(), before)

    def test_undo_of_killdatafolder_keeps_the_order(self) -> None:
        self.run_lines(
            "NewDataFolder a", "NewDataFolder :a:deep", "NewDataFolder b", "NewDataFolder :a:deeper",
            "Make/N=2 :a:one", "Make/N=2 two", "Make/N=2 :a:deep:three", "Make/N=2 :a:four", "Make/N=2 :b:five",
        )
        folders = [folder.name for folder in self.experiment.folders()]
        before = self.names()
        for line in ("KillDataFolder a", "KillDataFolder root:"):
            with self.subTest(line=line):
                self.run_lines(line)
                self.assertLess(len(self.names()), len(before))
                self.run_lines("Undo")
                self.assertEqual(self.names(), before)
                self.assertEqual([folder.name for folder in self.experiment.folders()], folders)

    # ------------------------------------------- names of operations
    def test_points_of_a_wave_named_like_an_operation_are_set(self) -> None:
        # WAVE, Silent and Sleep ignore the rest of their line: nothing was
        # set, and nothing said.
        for name in ("wave", "silent", "average"):
            with self.subTest(name=name):
                self.session.add(np.arange(4.0), name=name)
                self.run_lines(f"SetScale/P x,700,1,'{name}'")
                self.assertEqual(self.run_lines(f"{name}[1] = 100", f"{name}(702) += 5", f"{name}[3] = {{9}}"), "")
                self.assertEqual(self.values(name), [0, 100, 7, 9])
                self.run_lines(f"{name}[] = 7")
                self.assertEqual(self.values(name), [7, 7, 7, 7])
        # The operations stay what they are.
        self.assertEqual(self.printed("Print (1+2)*2", "Print (2) == 2"), ["6", "1"])
        self.assertEqual(self.run_lines("WAVE w = w1", "Silent 1"), "")

    def test_concatenate_takes_every_name_of_a_list(self) -> None:
        self.run_lines("KillWaves/A", "NewDataFolder sub")
        for name, value in (("a.h5:/entry/data", 1.0), ("b.h5:/entry/data", 2.0), ("my wave", 3.0)):
            self.session.add(np.full(2, value), name=name)
        self.assertEqual(self.run_lines('Concatenate/O WaveList("*",";",""), all'), "")
        self.assertEqual(self.values("all")[0], [[1, 1], [2, 2], [3, 3]])
        self.run_lines("Make/O/N=2 :sub:w2=4")
        line = "Concatenate/O \"'my wave';:sub:w2;root:'my wave';root:sub:w2;\", mixed"
        self.assertEqual(self.run_lines(line), "")
        self.assertEqual(self.values("mixed")[0], [[3, 3], [4, 4], [3, 3], [4, 4]])
        self.assertIn("no wave named 'gone'", self.run_lines('Concatenate/O "my wave;gone;", mixed'))

    # ------------------------------------------- against Igor's pages
    def test_a_1d_index_wave_takes_the_destination_as_1d(self) -> None:
        self.run_lines(
            "Make/O/D/N=(8,8) d2=0", "SetScale/P x,10,1,d2", "SetScale/P y,100,1,d2", "Make/O i1={23,45}",
            "d2[i1] = y + q + z + 1", "Make/O/D/N=(8,8) d3=0", "SetScale/P y,100,1,d3",
            "Make/O/N=(1,2) i2", "i2[0][0]={7}", "i2[0][1]={2}", "d3[i2] = y + q",
        )
        # Point 23 is row 7 of column 2 (8 rows); points count on as x does.
        d2 = self.wave("d2")[0]
        self.assertEqual((d2[2, 7], d2[5, 5], np.count_nonzero(d2)), (1, 1, 2))
        self.run_lines("d2[i1] = x + p")
        self.assertEqual(self.wave("d2")[0][2, 7], 10 + 23 + 23)
        # A 2D index wave has rows and columns: y is the column's.
        self.assertEqual(self.wave("d3")[0][2, 7], 102 + 2)

    def test_binarysearch_in_a_falling_wave(self) -> None:
        self.run_lines("Make/O/D fall={5,3,3,1}, igor={9,4,3,-6}, rise={1,3,3,5}")
        # The point p with fall[p] >= val > fall[p+1].
        found = 'BinarySearch(fall,3), BinarySearch(fall,5), BinarySearch(fall,4), BinarySearch(fall,2), BinarySearch(fall,1)'
        self.assertEqual(self.printed(f"Print {found}"), ["2  0  0  2  3"])
        self.assertEqual(self.printed("Print BinarySearch(fall,6), BinarySearch(fall,0)"), ["-1  -2"])
        # Igor's own example, and a rising wave.
        self.assertEqual(
            self.printed("Print BinarySearch(igor,2.5), BinarySearch(igor,10), BinarySearch(igor,-99)"), ["2  -1  -2"]
        )
        self.assertEqual(self.printed("Print BinarySearch(rise,3), BinarySearch(rise,5)"), ["2  3"])
