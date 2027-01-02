"""The scans of a data folder (pyathina.scans): which files are one, whether it
is finished, looking again and again on a drive that may go, and the notes. The
window is in test_scan_window."""

from __future__ import annotations

import builtins
import csv
import errno
import io
import ntpath
import os
import posixpath
import re
import shutil
import tempfile
import threading
import time
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pyathina import scans
from pyathina.experiment import Experiment
from pyathina.models import ImageStack
from pyathina.project_io import save_experiment_hdf5
from pyathina.scan_patterns import MAXPEEM, MAXPEEM_LINES, Rules, ScanLine, name_order, numbers_of, series_in, why_wrong
from pyathina.scans import (
    COLUMNS,
    IN_THE_FOLDER,
    NOTES_NAME,
    Finder,
    Going,
    ImageFile,
    LocalNotes,
    Note,
    Notes,
    NotesTable,
    Scan,
    Unreachable,
    imported_files,
    is_finished,
    key_of,
    match,
    merged,
    note_on,
    path_text,
    scan_name,
    scan_now,
    scans_of,
    size_text,
    started_text,
    state_text,
    usual_gap,
)
from tests.cloud_drive import CloudDrive

COLUMNS_THERE = LocalNotes.COLUMNS
START = datetime(2026, 6, 12, 10, 15, 30)
SESSION = "20260610"


def scan_files(
    folder: Path, scan_id: str, count: int, *, start: datetime = START, gap: float = 3.0, session: str = SESSION,
    numbered: bool = False, first: int = 0, size: int = 100, suffix: str = ".dat", clock_off: float = 0.0,
) -> list[Path]:
    """Files ``first`` to ``count`` of a scan as the instrument names them, with
    their times by the drive's clock, which may be ``clock_off`` seconds off."""
    folder.mkdir(parents=True, exist_ok=True)
    made = []
    for number in range(first, count):
        at = start + timedelta(seconds=gap * number)
        name = (
            f"{start:%Y%m%d_%H%M%S}-{session}-{scan_id}-{number:06d}{suffix}" if numbered
            else f"{at:%Y%m%d_%H%M%S}-{session}-{scan_id}{suffix}"
        )
        path = folder / name
        path.write_bytes(b"UKSOFT2001".ljust(size, b"\0"))
        written = at.timestamp() + clock_off
        os.utime(path, (written, written))
        made.append(path)
    return made


def later_than_before(folder: Path) -> None:
    """The time of the folder moves on, as it does from one look of athina to the
    next. In a test all is one moment: the clock of Windows goes in steps of
    16 ms, and a file of the same step leaves the folder's time as it was."""
    at = folder.stat().st_mtime_ns + 20_000_000
    os.utime(folder, ns=(at, at))


class Clock:
    """athina's own clock, as a test sets it."""

    now = 1000.0

    def __call__(self) -> float:
        return self.now


class FolderCase(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(os.path.realpath(folder.name)) / "data"
        self.root.mkdir()
        self.clock = Clock()
        self.finder = Finder(str(self.root), clock=self.clock)

    def look(self, later: float = 0.0, **options) -> dict[str, Scan]:
        """What a look finds so many seconds later, by ScanID or path."""
        self.clock.now += later
        return {scan.scan_id or scan.path: scan for scan in self.finder.look(**options).scans}

    def states(self, later: float = 0.0) -> dict[str, str]:
        return {name: state_text(scan) for name, scan in self.look(later).items() if scan.is_scan}


class NamesTests(unittest.TestCase):
    def test_what_a_name_says(self) -> None:
        self.assertEqual(scan_name("20260612_101530-20260610-0390.dat")[:4], (START, SESSION, "0390", -1))
        self.assertEqual(
            scan_name("20260428_092010-20260428-0019-000032.dat")[:4], (datetime(2026, 4, 28, 9, 20, 10), "20260428", "0019", 32)
        )
        for name in (
            "overview FOV 50.dat", "20260612_101530-20260610-0390_1.dat", "20261321_101530-20260610-0390.dat",
            "20260612_252846-20260610-0390.dat", "20260612_101530-20260019-0390.dat", "20260612_101530-20260610-.dat",
            "x20260612_101530-20260610-0390.dat", "20260612_101530-20260610-0390-1-2.dat", "20260612_101530-20260610-0390",
            "٢٠٢٦٠٦١٢_101530-20260610-0390.dat", "",
        ):
            self.assertIsNone(scan_name(name), name)

    def test_the_order_is_that_of_time(self) -> None:
        """The time in the names, then the running number, then the name."""

        def order(*names) -> list[str]:
            files = [ImageFile(name, 1, 0.0, scan_name(name)) for name in names]
            [scan] = scans_of("/f", "", files)
            return [file.name for file in scan.files]

        late, early = "20260613_000101-20260610-0390.dat", "20260612_235959-20260610-0390.dat"
        self.assertEqual(order(late, early), [early, late])  # past midnight
        numbered = [f"20260428_092010-20260428-0019-{number}.dat" for number in ("000009", "000010", "1000000", "999999")]
        self.assertEqual(order(*reversed(numbered)), [numbered[0], numbered[1], numbered[3], numbered[2]])

    def test_one_scan_is_of_one_kind_of_file(self) -> None:
        """A picture beside each image is none of the scan: it came in twice."""
        names = [f"20260612_10153{second}-20260610-0390{suffix}" for second in range(3) for suffix in (".dat", ".png", ".tif")]
        [scan] = scans_of("/f", "run", [ImageFile(name, 5, 0.0, scan_name(name)) for name in names])
        self.assertEqual((len(scan.files), scan.left_out, scan.size), (3, 6, 15))
        self.assertTrue(all(file.name.endswith(".dat") for file in scan.files))
        names = [name for name in names if not name.endswith(".dat")]
        [scan] = scans_of("/f", "run", [ImageFile(name, 5, 0.0, scan_name(name)) for name in names])
        self.assertTrue(all(file.name.endswith(".tif") for file in scan.files))

    def test_an_image_in_another_kind_of_file_is_not_dropped_without_a_word(self) -> None:
        """.tif and .tiff are one; and what is left out although no other file
        has this image is told."""

        def scan_of(*endings: str, sizes: dict[int, int] = {}, damaged: tuple[int, ...] = ()) -> Scan:
            names = [f"20260612_10153{at}-20260610-0390{ending}" for at, one in enumerate(endings) for ending in one.split()]
            files = [ImageFile(name, sizes.get(at, 5), 0.0, scan_name(name)) for at, name in enumerate(names)]
            others = [file for at, file in enumerate(files) if at in damaged]
            [scan] = scans_of("/f", "run", [file for file in files if file not in others], others)
            return scan

        def names(files) -> list[str]:
            return [file.name[14:15] + os.path.splitext(file.name)[1] for file in files]

        for endings in ((".tif", ".tiff", ".tif"), (".tiff", ".tiff", ".tif"), (".tif", ".TIF", ".tif")):
            scan = scan_of(*endings)
            self.assertEqual(names(scan.files), [f"{at}{ending}" for at, ending in enumerate(endings)])
            self.assertEqual((scan.left_out, scan.other_kind), (0, ()))
        scan = scan_of(".tif .tiff", ".tiff", ".tif")
        self.assertEqual((names(scan.files), scan.left_out, scan.other_kind), (["0.tif", "1.tiff", "2.tif"], 1, ()))
        scan = scan_of(".dat", ".png", ".dat .png")
        self.assertEqual((names(scan.files), scan.left_out, names(scan.other_kind)), (["0.dat", "2.dat"], 1, ["1.png"]))
        # A copy of an image that is empty or damaged itself is none that is missing, too.
        scan = scan_of(".tif .tiff", ".tif", ".tif", sizes={0: 0, 3: 0})
        self.assertEqual((names(scan.files), names(scan.empty)), (["0.tiff", "1.tif"], ["2.tif"]))
        scan = scan_of(".dat .png", ".dat", ".dat", damaged=(0,))
        self.assertEqual((names(scan.files), names(scan.no_image), scan.other_kind), (["1.dat", "2.dat"], ["0.dat"], ()))

    def test_how_the_list_writes_it(self) -> None:
        self.assertEqual(started_text(START, 2026), "12 Jun 10:15")
        self.assertEqual(started_text(START, 2027), "12 Jun 2026 10:15")
        self.assertEqual([size_text(size) for size in (57 * 8391010, 126 * 8391010, 8391010, 0)], ["478 MB", "1.06 GB", "8.4 MB", "0 B"])
        file = ImageFile("20260612_101530-20260610-0390.dat", 1, 0.0, scan_name("20260612_101530-20260610-0390.dat"))
        for finished, imported, said in (
            (None, 0, "running?"), (False, 0, "running"), (True, 0, "finished"), (True, 3, "finished, imported"), (False, 3, "running, imported"),
        ):
            scan = Scan("/f", ".", (file,), SESSION, "0390", finished=finished)
            self.assertEqual(state_text(scan, imported), said)
        self.assertEqual(path_text(scan), "(this folder)")
        single = Scan("/f", "a/b.dat", (ImageFile("b.dat", 1, 0.0),))
        self.assertEqual((state_text(single), state_text(single, 1), path_text(single)), ("", "imported", "a/b.dat"))


def rules(*patterns: str, folders: bool = False) -> Rules:
    return Rules(tuple(ScanLine("", pattern) for pattern in patterns), folders)


class PatternTests(unittest.TestCase):
    """What the user writes in Preferences > Scan List."""

    def read(self, pattern: str, name: str):
        """The ScanID, the running number and whether the ScanID is a text."""
        self.assertEqual(why_wrong(pattern), "")
        said = scan_name(name, rules(pattern))
        return said and (said.scan_id, said.number, said.is_text)

    def test_what_a_pattern_reads(self) -> None:
        for pattern, name, said in (
            ("{name}_{number}", "Co_scan12_0001.tif", ("Co_scan12", 1, True)),
            ("{name}_{number}_*", "Fe_L3_0012_avg.tif", ("Fe_L3", 12, True)),
            ("run{scan} image {number}", "run7 image 003.tif", ("7", 3, False)),
            ("*_scan{scan}", "Co_scan12.tif", ("12", -1, False)),
            ("{scan}", "0390.tif", ("0390", -1, False)),
            ("Fe[1]({scan})", "Fe[1](5).tif", ("5", -1, False)),  # all the rest is literal
            ("Fe[1]({scan})", "Fe1(5).tif", None),
            ("Run{scan}", "run7.tif", None),  # Co_1 and CO_1 can be two scans
            ("Co?{scan}", "Co_7.tif", ("7", -1, False)),
            ("Co?{scan}", "Co7.tif", None),
            ("{name}", "Co film (2).ome.tif", ("Co film (2).ome", -1, True)),
            ("{name}", "a\u030a.tif", ("å", -1, True)),
            ("{date} {name}", "20260231 Co.tif", None),  # no such day
        ):
            with self.subTest(pattern, name=name):
                self.assertEqual(self.read(pattern, name), said)

    def test_digits_are_read_whole(self) -> None:
        """"Co0012" as "Co001" and image 2 would tear scans apart, and join others."""
        for pattern, name, said in (
            ("{name}{number}", "Co0012.tif", ("Co", 12, True)),
            ("*{scan}", "run12.tif", ("12", -1, False)),
            ("*{scan}*", "run12a3.tif", ("12", -1, False)),
            ("?{scan}", "312.tif", None),
            ("{scan}?", "312.tif", None),
            ("{name}0{number}", "Co00012.tif", ("Co", 12, True)),
            ("2026*_{scan}", "20260612_12.tif", ("12", -1, False)),  # but these are literal
            ("run1?_{scan}", "run12_3.tif", ("3", -1, False)),
            ("{name}{number}", "LEED SV=28.5.tif", None),  # the end of a decimal number counts nothing
            ("*{scan}", "Co 28,5.tif", None),
            ("{name}.{number}", "run28.0005.tif", ("run28", 5, True)),  # with the point in the pattern it does
        ):
            with self.subTest(pattern, name=name):
                self.assertEqual(self.read(pattern, name), said)

    def test_the_time_and_the_session(self) -> None:
        said = scan_name("Co 7 101530 20260612 s20260610.tif", rules("Co {scan} {time} {date} s{session}"))
        self.assertEqual((said.taken, said.session), (START, SESSION))
        self.assertIsNone(scan_name("7_101530.tif", rules("{scan}_{time}")).taken)  # of no day
        self.assertIsNone(scan_name("7_251530.tif", rules("{scan}_{time}")))

    def test_the_first_ticked_line_that_fits_counts(self) -> None:
        lines = ScanLine("off", "{name}", False), ScanLine("one", "Co{scan}"), ScanLine("two", "{name}")
        found = [Rules(lines).read(name) for name in ("Co7.tif", "Fe7.tif")]
        self.assertEqual([(line.name, said.scan_id) for line, said in found], [("one", "7"), ("two", "Fe7")])

    def test_what_is_wrong_is_told(self) -> None:
        for pattern, said in (
            ("", "empty"), ("  ", "empty"), ("{scna}", "no word {scna}"), ("{}{scan}", "no word {}"), ("{scan", "on both sides"),
            ("scan}_{scan}", "on both sides"), ("{number}", "ScanID is missing"), ("{scan}{scan}", "twice"), ("{scan}_{name}", "only one"),
            ("{scan}{number}", "no digit"), ("{scan}0{number}", "no digit"), ("{scan}{time}{number}", "no digit"),
            ("{name}_{number}.tif", "ending .tif"), ("{name}.DAT", "ending .DAT"), ("run/{name}", "without its folders"),
        ):
            with self.subTest(pattern):
                self.assertIn(said, why_wrong(pattern))
                self.assertIsNone(scan_name("Co_1.tif", rules(pattern)))
        for line in MAXPEEM_LINES:
            self.assertEqual(why_wrong(line.pattern), "")

    def test_a_long_name_takes_no_time(self) -> None:
        """Every further * multiplied the steps by the length of the name: this
        would not end."""
        for pattern in ("*a*a*a*a*a*a*a*a*{scan}b", "*a*a*a*{name}a*a*a*a*{number}b", "*?*?*?*?*?*?{scan}?*?*?b"):
            for name in ("a" * 250, "1a" * 125, "1" * 250):
                self.assertIsNone(self.read(pattern, f"{name}.tif"))


class SeriesTests(unittest.TestCase):
    """The names in a folder that differ only in a number."""

    def order(self, *names: str) -> list[str]:
        numbers = numbers_of(series_in(names), names)
        return sorted(numbers, key=numbers.get)

    def test_what_is_a_series(self) -> None:
        for names in (
            ("scan101", "scan102"), ("scan9", "scan10"), ("Fe SV=58.6 1s", "Fe SV=59 1s"), ("Fe T=-5", "Fe T=10"), ("1", "02"),
            ("a 2026-06-12 1", "a 2026-06-12 2"), ("one 7",), ("a 1", "a 2", "over 2"), ("SV -1", "SV 0"), ("U_-1", "U_1"),
        ):
            self.assertTrue(series_in(names), names)
        for names in (
            (), ("over",), ("over", "under"), ("scan1", "Scan2"), ("a 1", "over 2"), ("a 1", "a 2", "b", "c"),
            ("20260612_101530", "20260612_101533", "20260613_101530"), ("a1 b1", "a1 b2", "a2 b1", "a2 b2"),
            ("a1 b1", "a1 b2", "a2 b1"),  # (either could be the one that counts)
            ("Fe3p hn=150 SV=58.6 ES200um", "LEED 28.5", "Co2p hn=850 SV=61 ES200um", "XAS 1"),
        ):
            self.assertEqual(series_in(names), "", names)
        self.assertEqual(series_in(["one 7"], alone=False), "")

    def test_one_more_image_changes_nothing(self) -> None:
        names = [f"scan{number}" for number in range(76)]
        self.assertEqual({series_in(names[:count]) for count in range(1, 77)}, {series_in([*names, "over 3"])})

    def test_the_order_of_the_numbers(self) -> None:
        for names in (
            ("a2", "a10", "a100"), ("SV=58.6", "SV=58.65", "SV=58.7", "SV=59", "SV=60.1"), ("T=-10", "T=-9.5", "T=0", "T=3"),
            ("x 5,5", "x 6", "x 10,25"), ("run 1.1", "run 1.2", "run 1.9", "run 1.10", "run 1.11", "run 2.1"),
            ("v 58.09", "v 58.1", "v 58.9"), ("Co-1", "Co-2", "Co-10"), ("Co -1", "Co -2", "Co -10"),
            ("SV -10 V", "SV -0.5 V", "SV 0 V", "SV 2 V"), ("-2", "-1", "0", "+1"),
            # A value with a unit, or after "=", is a decimal number beside 700.9, too.
            ("Fe 700.10 eV", "Fe 700.25 eV", "Fe 700.5 eV", "Fe 700.9 eV", "Fe 701.15 eV", "Fe 701.4 eV"),
            ("700,10eV_a", "700,5eV_a", "700,9eV_a"), ("E=700.10", "E=700.25", "E=700.9"), ("5.10K", "5.2K", "5.9K"),
            # A run that counts is none, whatever letters come after it.
            *(
                tuple(f"{before}1.{number}{after}" for number in (1, 2, 5, 9, 10, 11, 12))
                for before, after in (
                    ("run ", " K-edge"), ("run ", " K"), ("scan_", "_V_L3"), ("scan ", " T5K"), ("s", " Vg=2V"), ("s", " Ts = 5"),
                    ("Fe_", "_K2"), ("run ", " T-phase"), ("run ", " ML edge"), ("run ", " Vac"), ("run ", " mm-a"), ("run ", "_Mn"),
                )
            ),
            *(
                tuple(f"{before}1.{number}{after}" for number in (*range(1, 7), *range(8, 13)))  # one is missing
                for before, after in (("run=", ""), ("run ", " nm"), ("run ", "K"))
            ),
        ):
            self.assertEqual(self.order(*reversed(names)), list(names))
            # So are they joined into a stack, too, whatever else the names hold.
            files = [f"{name}{end}" for name in names for end in (" µ+.tif", " µ-.tif")]
            order = name_order(files)
            self.assertEqual(sorted(reversed(files), key=order.get), files)

    def test_the_order_of_names_with_several_numbers(self) -> None:
        for names in (
            ("over", "run_2 700.25", "run_2 700.5", "run_10 700", "run_10 700.75"),
            ("Fe 12.06.2026 9", "Fe 12.06.2026 10", "Fe 13.06.2026 1"), ("a-0042-002", "a-0042-010", "a-0043-001"),
            ("1", "1.5", "2", "b", "b 1"), ("run 1.1", "run 1.2", "run 1.10", "run 1.11"), ("s1.9 T=-5", "s1.9 T=4", "s1.10 T=-20"),
        ):
            order = name_order(names)
            self.assertEqual(sorted(reversed(names), key=order.get), list(names))


class OtherNamesCase(FolderCase):
    """Folders where the files are called in another way than at MAXPEEM."""

    def save(self, name: str, minutes: float = 0.0, size: int = 100) -> Path:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * size)
        at = START.timestamp() + 60 * minutes
        os.utime(path, (at, at))
        return path

    def read_with(self, *patterns: str, folders: bool = False) -> dict[str, Scan]:
        self.finder = Finder(str(self.root), rules(*patterns, folders=folders), clock=self.clock, before=self.finder)
        return self.look()


class OtherNamesTests(OtherNamesCase):
    def test_the_order_without_a_time(self) -> None:
        for at, number in enumerate((10, 2, 1)):  # written the other way round
            self.save(f"Co_{number}.tif", at)
            self.save(f"Fe {number}.tif", 5)  # copied in one moment
        found = self.read_with("{name}_{number}", "{name} *")
        self.assertEqual([file.name for file in found["Co"].files], ["Co_1.tif", "Co_2.tif", "Co_10.tif"])
        self.assertEqual([file.name for file in found["Fe"].files], ["Fe 1.tif", "Fe 2.tif", "Fe 10.tif"])
        found = self.read_with("{name}_*")
        self.assertEqual([file.name for file in found["Co"].files], ["Co_10.tif", "Co_2.tif", "Co_1.tif"])
        self.assertEqual((found["Co"].started, found["Co"].session), (START, ""))
        self.assertEqual(found["Co"].missing, [])

    def test_what_is_one_scan(self) -> None:
        for name in ("a/run7_1.tif", "a/run07_2.tif", "b/run7_1.tif"):
            self.save(name)
        self.read_with("run{scan}_{number}")
        self.assertEqual(sorted((scan.path, len(scan.files)) for scan in self.finder.look().scans), [("a", 2), ("b", 1)])
        texts = self.read_with("{name}_{number}")
        self.assertEqual(sorted((scan.path, scan.scan_id) for scan in self.finder.look().scans), [("a", "run07"), ("a", "run7"), ("b", "run7")])
        self.assertEqual(len({scan.key for scan in self.finder.look().scans}), 3)
        self.assertEqual(texts["run07"].name, "Scan run07")
        self.read_with("run{name}_{number}")
        self.assertEqual(len({scan.key for scan in self.finder.look().scans}), 3)  # 7 and 07 are two texts

    def test_running_and_finished_without_a_session(self) -> None:
        """A higher ScanID that began later says nothing: it can be of another
        instrument."""
        for number in range(4):
            self.save(f"a/run1_{number}.tif", number / 20)
        self.read_with("run{scan}_{number}")
        self.save("b/run2_0.tif", 1)
        self.assertEqual(self.states(3), {"1": "running?", "2": "running?"})
        self.save("a/run1_4.tif", 4 / 20)
        self.assertEqual(self.states(3)["1"], "running")
        self.assertEqual(self.states(14)["1"], "running")
        self.assertEqual(self.states(2)["1"], "finished")

    def rows(self) -> dict[str, tuple[str, int]]:
        return {name: (scan.path, len(scan.files)) for name, scan in self.look(30).items()}

    def test_a_folder_with_a_series_is_a_scan(self) -> None:
        """The others keep their rows, and so do files that a line fits."""
        for number in (10, 9, 101):
            self.save(f"deep/Co {number}.tif", 200 - number)
            self.save(f"deep/Co {number}.png")
        for name in ("deep/over 1.tif", "deep/run7_1.tif", "PES Fe3p hn=150 SV=58.6.tif", "LEED 28.5.tif"):
            self.save(name)
        (self.root / "deep" / "log 1.txt").write_text("no image")
        found = self.read_with("run{scan}_{number}", folders=True)
        singles = {name: (name, 1) for name in ("deep/over 1.tif", "PES Fe3p hn=150 SV=58.6.tif", "LEED 28.5.tif")}
        self.assertEqual(self.rows(), {"deep": ("deep", 3), "7": ("deep", 1), **singles})
        self.assertEqual([file.name for file in found["deep"].files], ["Co 9.tif", "Co 10.tif", "Co 101.tif"])
        self.assertEqual((found["deep"].left_out, found["deep"].missing), (3, []))
        self.assertEqual(scan_now(found["deep"]).files, found["deep"].files)
        self.assertEqual(sum(not scan.is_scan for scan in self.read_with("run{scan}_{number}").values()), 9)

    def test_the_chosen_folder_is_a_scan_until_it_has_a_folder(self) -> None:
        """Hidden ones and those of the system are none."""
        for number in (1, 2, 4):
            self.save(f"scan{number}.tif")
        for hidden in (".cache", "@eaDir"):
            (self.root / hidden).mkdir()
        self.assertEqual(self.read_with(folders=True)["data"].missing, [3])
        (self.root / "analysis").mkdir()
        self.assertEqual(self.rows(), {f"scan{number}.tif": (f"scan{number}.tif", 1) for number in (1, 2, 4)})
        (self.root / "analysis").rmdir()
        self.assertEqual(self.rows(), {"data": (".", 3)})

    def test_a_series_from_its_first_image_on(self) -> None:
        self.read_with(folders=True)
        self.save("a/scan1.tif")
        self.assertEqual(self.rows(), {"a": ("a", 1)})
        self.save("a/scan2.tif", 1)
        self.save("a/scan3.tif", 2, size=0)
        self.assertEqual(self.rows(), {"a": ("a", 2)})
        self.assertEqual(self.states(), {"a": "running"})
        self.assertEqual([file.name for file in self.look()["a"].empty], ["scan3.tif"])
        self.save("a/scan3.tif", 2)
        self.save("a/over 7.tif", 2)
        self.assertEqual(self.rows(), {"a": ("a", 3), "a/over 7.tif": ("a/over 7.tif", 1)})
        self.save("a/scan4.tif", 3)  # since the last look
        self.assertEqual([file.name for file in scan_now(self.look()["a"]).files], [f"scan{number}.tif" for number in range(1, 5)])
        self.assertEqual(self.states(1e4), {"a": "finished"})

    def test_an_image_beside_a_scan_with_a_line_is_no_series(self) -> None:
        scan_files(self.root / "a", "0390", 3)
        self.save("a/over FOV 50.tif")
        self.finder = Finder(str(self.root), clock=self.clock)
        self.assertEqual(self.rows(), {"0390": ("a", 3), "a/over FOV 50.tif": ("a/over FOV 50.tif", 1)})

    def test_a_line_that_reads_the_name_of_the_folder(self) -> None:
        """Two scans would have one ScanID, and their images be mixed."""
        for name in ("Co/Co_1.tif", "Co/Co_2.tif", "Co/over 1.tif", "Co/over 2.tif", "Co/over 3.tif"):
            self.save(name)
        found = self.read_with("{name}_{number}", folders=True)
        self.assertEqual([file.name for file in found["Co"].files], ["Co_1.tif", "Co_2.tif"])
        self.assertEqual(len(found), 4)

    def test_energies_are_not_missing(self) -> None:
        for name in ("a/hn=700.tif", "a/hn=702.tif", "a/hn=704.tif", "b/hn=1.tif", "b/hn=1.5.tif", "b/hn=2.tif", "b/hn=4.tif"):
            self.save(name)
        for energy in (700, 701, 702, 705, 720):
            self.save(f"c/Fe {energy} eV.tif")
            self.save(f"d/Fe{energy}.tif")
        found = self.read_with(folders=True)
        self.assertEqual((found["a"].missing, found["b"].missing, found["c"].missing), ([], [], []))
        self.assertEqual(found["d"].missing, [])  # (not one by one)

    def test_what_counts_in_the_names_of_a_series(self) -> None:
        for number, name in enumerate(("Co_{:03} K-edge", "img_{:03}_V_L3", "s_{:03}_T5K", "frame={:03}", "{}_nm_x")):
            for image in (1, 2, 4, 5, 6):
                self.save(f"{number}/{name.format(image)}.tif")
        for energy in (690, *range(700, 706), 720):
            self.save(f"energies/Fe {energy}.tif")
        found = self.read_with(folders=True)
        self.assertEqual([found[str(number)].missing for number in range(5)], 5 * [[3]])
        self.assertEqual(found["energies"].missing, [])

    def test_a_folder_of_other_files_is_none(self) -> None:
        """Files that have only the folder in common are looked at one by one."""
        for number in range(3):
            self.save(f"table {number}.dat")
        self.assertEqual(self.read_with(folders=True), {})
        for number in range(2):  # they do not count beside images
            self.save(f"scan{number}.dat").write_bytes(b"UKSOFT2001")
        self.save("scan2.dat")
        found = self.look(30)
        self.assertEqual([(name, len(scan.files), len(scan.no_image)) for name, scan in found.items()], [("data", 2, 1)])
        self.assertEqual([file.name for file in scan_now(found["data"]).no_image], ["scan2.dat"])

    def test_the_rows_of_all_kinds_have_an_order(self) -> None:
        for name in ("Co.tif", "12.tif", "a b.tif"):
            self.save(name)
        found = self.read_with("{scan}", "C{name}").values()
        self.assertEqual([scan.scan_id for scan in sorted(found, key=lambda scan: (scan.is_scan, scan.rank))], ["", "12", "o"])


class FindingTests(FolderCase):
    def test_scans_and_single_images_at_any_depth(self) -> None:
        scan_files(self.root / "#0 XAS LH" / "raw", "0390", 4)
        scan_files(self.root / "#0 XAS LH" / "raw", "0391", 3, start=START + timedelta(minutes=5))  # two in one folder
        scan_files(self.root / "a" / "b" / "c" / "d", "0390", 2, session="20260611")  # another session, the same ScanID
        scan_files(self.root, "0001", 2, session="20260428", numbered=True)
        for name in ("overview FOV 50.dat", "sample.tif", "two.TIFF", "h.h5", "array.npy"):
            (self.root / name).write_bytes(b"UKSOFT2001 and so on")
        found = self.finder.look()
        self.assertEqual(
            sorted((scan.session, scan.scan_id, scan.path, len(scan.files)) for scan in found.scans),
            [
                ("", "", "array.npy", 1), ("", "", "h.h5", 1), ("", "", "overview FOV 50.dat", 1), ("", "", "sample.tif", 1),
                ("", "", "two.TIFF", 1), ("20260428", "0001", ".", 2), (SESSION, "0390", "#0 XAS LH/raw", 4),
                (SESSION, "0391", "#0 XAS LH/raw", 3), ("20260611", "0390", "a/b/c/d", 2),
            ],
        )
        self.assertEqual((found.folders, found.unreadable), (7, []))
        scan = next(scan for scan in found.scans if scan.scan_id == "0391")
        self.assertEqual((scan.started, scan.size), (START + timedelta(minutes=5), 300))
        self.assertTrue(all(Path(path).is_file() for path in scan.paths))

    def test_what_is_no_image_is_not_listed(self) -> None:
        for name in (
            "log.txt", "spectrum.csv", "scan.dat.part", "scan.dat.crdownload", "Unconfirmed 1.crdownload", ".hidden.dat",
            "._scan.dat", "~$scan.dat", "movie.avi", "map_a.xim", "igor.pxp", NOTES_NAME, "no suffix",
        ):
            (self.root / name).write_bytes(b"UKSOFT2001")
        (self.root / "nothing in it.dat").write_bytes(b"")
        (self.root / "columns.dat").write_text("x y\n1 2\n")  # text
        (self.root / "not stxm.hdr").write_text("something else")
        experiment = Experiment()
        experiment.add_stack(ImageStack(np.ones((1, 4, 4)), name="w1"))
        save_experiment_hdf5(experiment, self.root / "my experiment.h5")
        for folder in (".Trashes", "@eaDir", "#recycle", "$RECYCLE.BIN", "scan.dat.download"):
            scan_files(self.root / folder, "0390", 2)
        (self.root / "ptycho.hdf5").write_bytes(b"x")
        (self.root / "ptycho_eiger.hdf5").write_bytes(b"x")  # read with the one before
        (self.root / "map.hdr").write_text("ScanDefinition = {}")
        self.assertEqual(sorted(self.look()), ["map.hdr", "ptycho.hdf5"])

    def test_links_that_lead_in_circles(self) -> None:
        scan_files(self.root / "z", "0390", 2)
        elsewhere = Path(tempfile.mkdtemp(dir=self.root.parent))
        scan_files(elsewhere / "in", "0391", 2)
        try:
            os.symlink(self.root, self.root / "a round", target_is_directory=True)
            os.symlink(self.root / "z", self.root / "a link to z", target_is_directory=True)
            os.symlink(elsewhere, self.root / "elsewhere", target_is_directory=True)
            os.symlink(elsewhere, elsewhere / "in" / "itself", target_is_directory=True)
            os.symlink(self.root / "nowhere", self.root / "broken", target_is_directory=True)
        except OSError:
            self.skipTest("no links on this computer")
        found = [(scan.scan_id, scan.path) for scan in self.finder.look().scans]
        self.assertEqual(sorted(found), [("0390", "z"), ("0391", "elsewhere/in")])  # each once, in its own place

    def test_what_a_cloud_drive_keeps_is_not_read(self) -> None:
        (self.root / "text.dat").write_text("x y\n1 2\n")
        drive = CloudDrive(self, self.root / "text.dat")
        self.assertEqual(sorted(self.look()), ["text.dat"])
        self.assertEqual(drive.read_early, [])
        drive.online.clear()
        self.assertEqual(sorted(self.look()), [])  # it is here, and is text

    def test_only_what_may_have_changed_is_listed_again(self) -> None:
        old = scan_files(self.root / "old", "0389", 3, start=START - timedelta(hours=1))
        now = scan_files(self.root / "now", "0390", 3)
        long_ago = scan_files(self.root / "long ago", "0200", 3, start=START - timedelta(days=9))[0]
        os.utime(long_ago.parent, (long_ago.stat().st_mtime,) * 2)
        listed: list[str] = []
        real = os.scandir

        def scandir(path):
            listed.append(os.path.basename(path))
            return real(path)

        def folders(**options) -> list[str]:
            listed.clear()
            self.look(1.0, **options)
            return sorted(listed)

        with patch("os.scandir", scandir):
            everything = ["data", "long ago", "now", "old"]
            self.assertEqual(folders(), everything)
            # Once more: a file can have come in the same moment as the last one.
            self.assertEqual(folders(), ["data", "now", "old"])
            self.assertEqual(folders(), ["data", "now"])  # a scan that may be running
            self.assertEqual(folders(everything=True), everything)
            self.assertEqual(folders(), ["data", "now"])
            old[0].with_name("one more.dat").write_bytes(b"UKSOFT2001")
            later_than_before(old[0].parent)
            self.assertEqual(folders(), ["data", "now", "old"])
            self.assertEqual(folders(), ["data", "now", "old"])
            self.clock.now += 100
            self.assertEqual(folders(), ["data", "now"])
            self.assertEqual(folders(), ["data"])  # it is finished
            seen = [folders() for _ in range(scans.EVERYTHING_EACH)]
            self.assertEqual(seen.count(everything), 1)  # for drives that do not keep when a folder changed
        self.assertEqual(len(now), 3)

    def test_a_folder_that_cannot_be_read_keeps_what_was_known(self) -> None:
        scan_files(self.root / "a" / "in it", "0390", 3)
        scan_files(self.root / "b", "0391", 3, start=START + timedelta(minutes=5))
        self.assertEqual(sorted(self.look()), ["0390", "0391"])
        real, broken = os.scandir, {}

        def scandir(path):
            if os.path.basename(path) in broken:
                raise broken[os.path.basename(path)]
            return real(path)

        with patch("os.scandir", scandir):
            broken["a"] = OSError(errno.EIO, "Input/output error")
            look = self.finder.look()
            self.assertEqual((sorted(scan.scan_id for scan in look.scans), look.unreadable), (["0390", "0391"], ["a"]))
            broken["a"] = FileNotFoundError(errno.ENOENT, "gone")  # deleted just now, or the drive goes
            look = self.finder.look()
            self.assertEqual((len(look.scans), look.unreadable), (2, []))
            for error, said in (
                (OSError(errno.EIO, "Input/output error"), "The folder cannot be read: Input/output error."),
                (FileNotFoundError(errno.ENOENT, "gone"), "The folder is not there now."),
                (PermissionError(errno.EACCES, "no"), "The folder cannot be read: no permission."),
            ):
                broken["data"] = error
                with self.assertRaises(Unreachable) as caught:
                    self.finder.look()
                self.assertEqual(str(caught.exception), said)
            broken.clear()
            self.assertEqual(sorted(self.look()), ["0390", "0391"])
        for path in sorted((self.root / "a").rglob("*"), reverse=True):
            path.unlink() if path.is_file() else path.rmdir()
        (self.root / "a").rmdir()
        self.assertEqual(sorted(self.look()), ["0391"])  # it is really gone

    def test_a_drive_that_leaves_an_empty_folder_behind(self) -> None:
        scan_files(self.root / "a", "0390", 3)
        self.look()
        real = os.stat

        def of_another_drive(path, *args, **options):
            info = real(path, *args, **options)
            if str(path) == str(self.root):
                return SimpleNamespace(st_dev=info.st_dev + 1, st_ino=info.st_ino, st_mtime_ns=info.st_mtime_ns)
            return info

        empty = tempfile.mkdtemp(dir=self.root.parent)
        with patch("os.stat", of_another_drive), patch("os.scandir", lambda _path, real=os.scandir: real(empty)):
            with self.assertRaisesRegex(Unreachable, "is its drive connected"):
                self.finder.look()
        self.assertEqual(list(self.look()), ["0390"])

    def test_a_look_stops_when_it_is_told_to(self) -> None:
        scan_files(self.root / "a", "0390", 5)
        going = Going()
        going.stopped = True
        self.assertIsNone(self.finder.look(going=going))
        self.assertEqual(list(self.look()), ["0390"])

    def test_the_first_look_tells_what_it_has_so_far(self) -> None:
        for number in range(5):
            scan_files(self.root / f"run {number}", f"039{number}", 2, start=START + timedelta(minutes=number))
        parts, real = [], os.scandir

        def slowly(path):
            self.clock.now += 0.6
            return real(path)

        with patch("os.scandir", slowly):
            look = self.finder.look(part=lambda part: parts.append(len(part.scans)))
        self.assertEqual(parts, sorted(parts))
        self.assertGreater(len(parts), 1)
        self.assertEqual(len(look.scans), 5)
        parts.clear()
        with patch("os.scandir", slowly):
            self.finder.look(everything=True, part=lambda part: parts.append(part))
        self.assertEqual(parts, [])  # the list is there

    def test_the_files_that_are_there_now(self) -> None:
        scan_files(self.root / "a", "0390", 3)
        scan_files(self.root / "a", "0391", 3, start=START + timedelta(minutes=5))
        scan = self.look()["0390"]
        scan_files(self.root / "a", "0390", 5, first=3)
        now = scan_now(scan)
        self.assertEqual((len(now.files), now.path, now.scan_id), (5, "a", "0390"))
        for path in (self.root / "a").iterdir():
            path.unlink()
        with self.assertRaisesRegex(Unreachable, "Its files are no longer there"):
            scan_now(scan)

    def test_files_that_went_since_the_list_was_read(self) -> None:
        """They were not missed; and others of the same name got the note."""
        files = scan_files(self.root / "a", "0390", 4)
        scan = self.look()["0390"]
        self.assertEqual(scan_now(scan).gone, ())
        files[1].unlink()
        self.assertEqual([file.name for file in scan_now(scan).gone], [files[1].name])
        for path in files:
            path.unlink(missing_ok=True)
        scan_files(self.root / "a", "0390", 4, start=START + timedelta(hours=1))
        with self.assertRaisesRegex(Unreachable, "other files now"):
            scan_now(scan)
        self.assertEqual(scan_now(self.look(everything=True)["0390"]).gone, ())

    def test_a_long_gap_in_the_numbers(self) -> None:
        """From twice as many numbers as files on, nothing was told."""

        def missing(numbers, name="20260612_101530-20260610-0390-{:06}.dat") -> list:
            [scan] = scans_of("/f", "", [ImageFile(name.format(n), 1, 0.0, scan_name(name.format(n))) for n in numbers])
            return scan.missing

        for numbers, said in (
            ((0, 1, 2, 9, 10, 11), ["3 to 8"]), ((0, 1, 2, 10, 11, 12), ["3 to 9"]), ((0, 1, 2, 20, 21, 22), ["3 to 19"]),
            ((0, 1, 2, 900_000, 900_001), ["3 to 899999"]), ((0, 1, 4, 5, 7), [2, 3, 6]), (range(9), []),
            ((1, 11, 20, 32), []),
        ):
            self.assertEqual(missing(numbers), said, numbers)

    def test_a_scan_that_has_grown_since_is_running(self) -> None:
        scan_files(self.root, "0390", 5)
        self.look()
        self.assertTrue((scan := self.look(20)["0390"]).finished)
        self.assertTrue(scan_now(scan).finished)
        scan_files(self.root, "0390", 7, first=5)
        self.assertEqual((len(scan_now(scan).files), scan_now(scan).finished), (7, False))

    def test_what_has_the_name_of_a_scan_and_is_no_image(self) -> None:
        """An experiment saved beside the raw files, a table of the energies."""
        experiment = Experiment()
        experiment.add_stack(ImageStack(np.ones((3, 8, 8)), name="result"))
        for suffix in (".h5", ".dat", ".tif"):
            with self.subTest(suffix):
                folder = self.root / suffix[1:]
                files = scan_files(folder, "0390", 3, suffix=suffix)
                if suffix == ".h5":
                    for number, path in enumerate(files):
                        path.write_bytes(b"\x89HDF\r\n" + b"\0" * number)  # packed: of different sizes
                self.finder = Finder(str(folder), clock=self.clock)
                self.assertEqual(self.states(), {"0390": "running?"})
                other = folder / f"20260612_101530-{SESSION}-0390-000000{'.h5' if suffix == '.h5' else '.dat'}"
                if suffix == ".h5":
                    save_experiment_hdf5(experiment, other)
                else:
                    other.write_text("energy I0\n700 1.0\n")
                scan = self.look(1)["0390"]
                self.assertEqual(([file.name for file in scan.files], state_text(scan)), ([path.name for path in files], "running?"))
                self.assertEqual(scan_now(scan).files, scan.files)
                # Where there was no time to look inside it is seen at the next look.
                self.finder = Finder(str(folder), clock=self.clock)
                with patch("pyathina.scans.LOOK_INSIDE_S", -1.0):
                    self.look()
                scan = self.look(1)["0390"]
                self.assertEqual((len(scan.files), state_text(scan)), (3, "running?"))

    def test_a_damaged_image_is_told(self) -> None:
        """Cut short and filled with zeros it is none; but it was one, and all
        after it move up. Only of the same kind: beside a TIFF series a table is
        a table."""
        files = scan_files(self.root / "a", "0390", 6, numbered=True)
        written = files[3].stat().st_mtime
        files[3].write_bytes(bytes(40))
        os.utime(files[3], (written, written))
        scan_files(self.root / "b", "0391", 3, suffix=".tif")
        (self.root / "b" / f"20260612_101530-{SESSION}-0391-000001.dat").write_text("energy I0\n700 1.0\n")
        for found in (self.look(), self.look()):
            for scan in (found["0390"], scan_now(found["0390"])):
                self.assertEqual([file.said.number for file in scan.files], [0, 1, 2, 4, 5])
                self.assertEqual([file.name for file in scan.no_image], [files[3].name])
                self.assertEqual(scan.missing, [])  # it is there
            for scan in (found["0391"], scan_now(found["0391"])):
                self.assertEqual((len(scan.files), scan.no_image), (3, ()))

    def test_a_drive_that_fails_while_a_file_is_looked_into(self) -> None:
        """No answer is no answer: it is asked again."""
        (self.root / "map.hdr").write_text("ScanDefinition = {}")
        (self.root / "columns.dat").write_text("x y\n1 2\n")
        real = open

        def fails(path, *args, **options):
            if str(path).startswith(str(self.root)):
                raise OSError(errno.EIO, "Input/output error")
            return real(path, *args, **options)

        with patch("builtins.open", fails), patch("io.open", fails):
            self.assertEqual(sorted(self.look()), ["columns.dat", "map.hdr"])
        self.assertEqual(sorted(self.look()), ["map.hdr"])
        self.assertEqual(sorted(self.look(everything=True)), ["map.hdr"])

    def test_empty_files_and_numbers_that_are_missing(self) -> None:
        files = scan_files(self.root, "0390", 7, numbered=True)
        files[2].write_bytes(b"")
        files[6].write_bytes(b"")
        files[4].unlink()
        for scan in (self.look()["0390"], scan_now(self.look()["0390"])):
            self.assertEqual([file.said.number for file in scan.files], [0, 1, 3, 5])
            self.assertEqual(([file.said.number for file in scan.empty], scan.missing), ([2, 6], [4]))
        self.look()
        files[6].write_bytes(b"UKSOFT2001".ljust(100, b"\0"))  # filled at last
        os.utime(self.root, (1e9, 1e9))
        self.assertEqual(len(self.look()["0390"].files), 5)
        for path in files:
            path.unlink(missing_ok=True)
        scan_files(self.root, "0391", 9, numbered=True, first=8)[0].write_bytes(b"")
        self.assertEqual(self.look(), {})
        with self.assertRaisesRegex(Unreachable, "are no longer there"):
            scan_now(scan)
        self.assertEqual(scans_of("/f", "", [
            ImageFile(name, 1, 0.0, scan_name(name)) for name in (f"20260612_101530-{SESSION}-0390-{10 * k}.dat" for k in range(9))
        ])[0].missing, [])  # they do not count one by one

    def test_a_single_image_that_changes_in_its_place(self) -> None:
        """Written over, or with more images in it: the folder does not tell."""
        (self.root / "a").mkdir()
        for number in range(30):
            path = self.root / "a" / f"image {number}.tif"
            path.write_bytes(b"x")
            os.utime(path, (1e9 + number, 1e9 + number))
        self.finder = Finder(str(self.root), Rules(folders=False), clock=self.clock)
        for _ in range(3):
            self.look(30)
        old, new = self.root / "a" / "image 0.tif", self.root / "a" / "image 29.tif"
        for path in (old, new):
            path.write_bytes(b"more")
            os.utime(path, (2e9, 2e9))
        found = self.look(30)
        self.assertEqual([found[f"a/image {number}.tif"].size for number in (0, 29)], [1, 4])  # the newest are asked
        self.finder.watched = (str(old),)  # and those that are chosen
        self.assertEqual(self.look(30)["a/image 0.tif"].size, 4)

    def test_the_night_summer_time_ends(self) -> None:
        """The names have the hour from two to three twice. (In whatever time zone
        athina runs: the beamline may be in another one.)"""
        ends = datetime(2026, 10, 25, 3)
        for clock_off in (-7200.0, 0.0, 55.0, 36000.0):

            def order(count: int, begun: float, gap: float, written=lambda real, _number: real) -> list[int]:
                files = {}
                for number in range(count):
                    real = begun + gap * number  # from the moment the clocks go back
                    name = f"{ends + timedelta(seconds=real - (3600 if real >= 0 else 0)):%Y%m%d_%H%M%S}-20261024-0012.dat"
                    files[name] = number, ImageFile(name, 1, 1.8e9 + clock_off + written(real, number), scan_name(name))
                self.assertEqual(len(files), count)
                [scan] = scans_of("/f", "", [files[name][1] for name in sorted(files)])
                return [files[file.name][0] for file in scan.files]

            for count, begun, gap in ((9, -1800, 700), (300, -500, 3), (2, -30, 40), (20, 60, 100)):
                self.assertEqual(order(count, begun, gap), list(range(count)))
            by_name = [3, 4, 5, 0, 6, 1, 7, 2, 8]
            self.assertEqual(order(9, -1800, 700, lambda _real, number: 5.0 * (number % 4)), by_name)  # copied: they tell nothing

    def test_files_that_were_copied_an_hour_apart(self) -> None:
        """Two images an hour apart whose files got their times the other way
        round look like the end of summer time. Only then can it be that."""

        def order(*names: str, written: tuple[float, ...]) -> list[str]:
            files = [ImageFile(name, 1, 1.8e9 + at, scan_name(name)) for name, at in zip(names, written)]
            return [file.name for file in scans_of("/f", "", files)[0].files]

        for day in ("20260612", "20261025"):  # and the day of that night
            one, two, three = (f"{day}_{clock}-{SESSION}-0390.dat" for clock in ("130000", "135930", "140000"))
            self.assertEqual(order(one, three, written=(3, 0)), [one, three])
            self.assertEqual(order(one, two, written=(3, 0)), [one, two])
        one, two = (f"20261025_{clock}-{SESSION}-0390.dat" for clock in ("013000", "023000"))
        self.assertEqual(order(one, two, written=(3, 0)), [one, two])  # not in one hour of the clock
        numbered = [f"20261025_021500-{SESSION}-0390-{number:06d}.dat" for number in range(4)]  # one saved again later
        self.assertEqual(order(*numbered, written=(0, 3600, 6, 9)), numbered)

    def test_which_files_are_in_the_experiment(self) -> None:
        files = scan_files(self.root / "a", "0390", 3)
        scan_files(self.root / "b", "0390", 3)  # a copy: other files of the same names
        found = self.finder.look().scans
        self.assertEqual(imported_files(found, []), {})
        real = {Path(os.path.realpath(path)) for path in files[:2]}
        self.assertEqual(imported_files(found, real), {("a", 20260610, 390): 2})


class FinishedTests(FolderCase):
    """By athina's own clock from look to look, and by the times of the files
    only among each other."""

    def test_a_scan_that_runs_and_ends(self) -> None:
        folder = self.root / "a"
        scan_files(folder, "0390", 5)
        self.assertEqual(self.states(), {"0390": "running?"})  # one look, and nothing to tell it by
        self.assertEqual(self.states(10), {"0390": "running?"})
        scan_files(folder, "0390", 6, first=5)
        self.assertEqual(self.states(4), {"0390": "running"})
        self.assertEqual(self.states(14), {"0390": "running"})  # five times 3 s are not over
        self.assertEqual(self.states(1.5), {"0390": "finished"})
        self.assertEqual(self.states(1), {"0390": "finished"})
        scan_files(folder, "0390", 7, first=6)  # it had only paused
        later_than_before(folder)
        self.assertEqual(self.states(1), {"0390": "running"})
        self.assertEqual(self.states(16), {"0390": "finished"})

    def test_two_looks_are_enough_for_an_old_one(self) -> None:
        scan_files(self.root / "a", "0390", 5)
        self.states()
        self.assertEqual(self.states(16), {"0390": "finished"})

    def test_the_time_is_that_between_two_looks(self) -> None:
        """Not what one of them takes, on a slow drive."""
        scan_files(self.root / "a", "0390", 5)
        real = os.scandir

        def slowly(path):
            self.clock.now += 40
            return real(path)

        with patch("os.scandir", slowly):
            self.assertEqual(self.states(), {"0390": "running?"})
            self.assertEqual(self.states(5), {"0390": "finished"})  # 40 s for the folder above it, and 5
        self.finder = Finder(str(self.root / "a"), clock=self.clock)
        with patch("os.scandir", slowly):
            self.assertEqual(self.states(), {"0390": "running?"})
            self.assertEqual(self.states(5), {"0390": "running?"})  # quiet for 5 s, as far as anyone knows

    def test_a_newer_scan_of_the_session_ends_it(self) -> None:
        scan_files(self.root / "a", "0390", 5)
        scan_files(self.root / "b", "0391", 1, start=START + timedelta(seconds=13))
        self.assertEqual(self.states(), {"0390": "finished", "0391": "running?"})

    def test_the_counter_or_the_clock_was_set_back(self) -> None:
        """A higher ScanID that began before says nothing, nor a lower one that
        began later."""
        start = START + timedelta(seconds=14)
        scan_files(self.root / "a", "0391", 5)
        scan_files(self.root / "b", "0001", 2, start=start)
        self.assertEqual(self.states(), {"0391": "running?", "0001": "running?"})
        scan_files(self.root / "c", "0002", 1, start=start + timedelta(seconds=4))
        self.assertEqual(self.states(1), {"0391": "running?", "0001": "finished", "0002": "running?"})

    def test_another_session_has_scans_of_the_same_numbers(self) -> None:
        scan_files(self.root / "a", "0390", 5)
        scan_files(self.root / "b", "0400", 5, session="20260611", start=START + timedelta(seconds=2))
        self.assertEqual(self.states(), {"0390": "running?", "0400": "running?"})

    def test_files_that_are_much_younger_tell_it_at_the_first_look(self) -> None:
        scan_files(self.root / "a", "0019", 5, session="20260428", start=datetime(2026, 4, 28, 9, 20, 10))
        scan_files(self.root / "b", "0390", 5)
        self.assertEqual(self.states(), {"0019": "finished", "0390": "running?"})

    def test_the_clocks_of_two_computers_that_write_there(self) -> None:
        """One is minutes ahead: the scan of the other has just grown, and runs."""
        scan_files(self.root / "a", "0390", 5)
        scan_files(self.root / "b", "0007", 1, session="20260611", clock_off=300)
        self.assertEqual(self.states()["0390"], "running?")
        scan_files(self.root / "c", "0012", 1, session="20260401", clock_off=86400)  # and one by a day
        for count in (15, 25, 35):
            scan_files(self.root / "a", "0390", count, first=count - 10)
            self.assertEqual(self.states(30)["0390"], "running")
        self.assertEqual(self.states(16)["0390"], "finished")

    def test_a_look_that_takes_long(self) -> None:
        """What was written while it went on tells nothing of a folder that was
        listed at its beginning."""
        scan_files(self.root / "a", "0390", 5)
        scan_files(self.root / "z", "0007", 5, session="20260611", clock_off=700)
        real = os.scandir

        def slowly(path):
            self.clock.now += 900 if str(path).endswith("z") else 0
            return real(path)

        os.utime(self.root / "z", (1e9, 1e9))  # so it is looked at last
        with patch("os.scandir", slowly):
            self.assertEqual(self.states()["0390"], "running?")
        self.finder = Finder(str(self.root), clock=self.clock)
        self.assertEqual(self.states()["0390"], "finished")

    def test_the_clocks_are_never_compared(self) -> None:
        """The drive's clock is minutes, or years, away from this computer's."""
        for off in (-3600.0, -200.0, 200.0, 3600.0, 4e8):
            with self.subTest(off):
                folder = Path(tempfile.mkdtemp(dir=self.root.parent))
                self.finder = Finder(str(folder), clock=self.clock)
                scan_files(folder / "a", "0390", 5, start=datetime.now(), clock_off=off)
                self.assertEqual(self.states(), {"0390": "running?"})
                scan_files(folder / "a", "0390", 6, first=5, start=datetime.now(), clock_off=off)
                self.assertEqual(self.states(3), {"0390": "running"})
                self.assertEqual(self.states(16), {"0390": "finished"})

    def test_the_usual_gap(self) -> None:
        def gap(*names_and_times) -> float:
            files = [ImageFile(name, 1, written, scan_name(name)) for name, written in names_and_times]
            return usual_gap(scans_of("/f", "", files)[0])

        def own(seconds) -> str:
            return f"{START + timedelta(seconds=seconds):%Y%m%d_%H%M%S}-{SESSION}-0390.dat"

        def numbered(number) -> str:
            return f"20260428_092010-20260428-0019-{number:06d}.dat"

        self.assertEqual(gap(*((own(3 * k), 0.0) for k in range(9))), 3.0)
        self.assertEqual(gap((own(0), 0), (own(3), 0), (own(1803), 0), (own(1806), 0), (own(1809), 0)), 3.0)  # a pause is not usual
        self.assertEqual(gap(*((numbered(k), 100.0 + 20 * k) for k in range(5))), 20.0)  # one time in all names
        self.assertEqual(gap(*((numbered(k), 100.0 + 0.1 * k) for k in range(5))), scans.SHORTEST_GAP_S)
        self.assertEqual(gap((numbered(0), 5.0)), scans.UNKNOWN_GAP_S)
        slow = [(numbered(k), 600.0 * k) for k in range(4)]
        self.assertEqual(gap(*slow), 600.0)

    def test_one_function_decides(self) -> None:
        scan_files(self.root / "a", "0390", 5)
        self.states()
        with patch("pyathina.scans.is_finished", return_value=False) as asked:
            self.assertEqual(self.states(1000), {"0390": "running"})
        scan, seen, newer, _last = asked.call_args.args
        self.assertEqual((scan.scan_id, scan.session, newer, seen.quiet), ("0390", SESSION, None, 1000.0))
        with patch("pyathina.scans.is_finished", return_value=True):
            self.assertEqual(self.states(1), {"0390": "finished"})
        with patch("pyathina.scans.is_finished", return_value=False) as asked:  # and it can take that back
            self.assertEqual((self.states(1), self.states(1)), ({"0390": "running"},) * 2)
        self.assertEqual(asked.call_count, 2)
        self.assertIs(is_finished(scan, scans.Seen(5, 1, 0.0), scan, 0.0), True)


def lines(raw: bytes, delimiter: str = ",") -> list[list[str]]:
    return list(csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), delimiter=delimiter))


class NotesCase(FolderCase):
    def setUp(self) -> None:
        super().setUp()
        scan_files(self.root / "#0 XAS LH" / "raw", "0390", 3)
        scan_files(self.root / "#1 XAS LV" / "raw", "0391", 3, start=START + timedelta(minutes=5))
        (self.root / "overview.dat").write_bytes(b"UKSOFT2001")
        self.found = self.look()
        self.local = LocalNotes(self.root.parent / "settings" / NOTES_NAME)
        self.addCleanup(self.local.typing_ended)  # Windows removes no file that is open
        self.file = self.root / NOTES_NAME
        self.notes = self.open()

    def open(self) -> Notes:
        """As another athina, or this one the next day."""
        notes = Notes(str(self.root), self.local)
        notes.read()
        return notes

    def elsewhere(self) -> Notes:
        """An athina on another computer, which has written nothing here."""
        notes = Notes(str(self.root), LocalNotes(Path(tempfile.mkdtemp(dir=self.root.parent)) / NOTES_NAME))
        notes.read()
        return notes

    def waits(self) -> list[Note]:
        """What waits on this computer for the folder."""
        return [note for note in self.local.of(str(self.root)) if note.state == scans.WAITING]

    def excel_saves(self, raw: bytes, notes: Notes | None = None) -> None:
        """The file as it was before, and the next look."""
        self.file.write_bytes(raw)
        (notes or self.notes).read()

    def texts(self, notes: Notes | None = None) -> dict[str, str]:
        texts = (notes or self.notes).texts(scan.key for scan in self.found.values())
        return {name: texts[scan.key] for name, scan in self.found.items() if scan.key in texts}

    def type(self, name: str, text: str, *, notes: Notes | None = None, write: bool = True) -> None:
        notes = notes or self.notes
        scan = self.found[name]
        self.assertEqual(notes.type(scan, text, self.texts(notes).get(name, "")), "")
        if write:
            self.assertTrue(notes.write(), notes.problem)


class OtherNotesTests(OtherNamesCase):
    """Notes on scans whose ScanID is any text, and where the settings change."""

    def setUp(self) -> None:
        super().setUp()
        self.local = LocalNotes(self.root.parent / "local" / NOTES_NAME)
        self.addCleanup(self.local.typing_ended)  # Windows removes no file that is open
        self.file = self.root / NOTES_NAME

    def notes(self) -> tuple[Notes, dict]:
        """As the window has them, for the scans that were found last."""
        notes = Notes(str(self.root), self.local, self.finder.rules)
        notes.read()
        found = {scan.key: scan for scan in self.finder.look().scans}
        notes.set_series(found.values())
        return notes, found

    def texts(self) -> dict[str, str]:
        notes, found = self.notes()
        texts = notes.texts(found, lambda key: scans.started_of(found[key]))
        return {found[key].scan_id or found[key].path: text for key, text in texts.items()}

    def nowhere(self) -> list[str]:
        notes, found = self.notes()
        return [note.text for note in notes.of_nothing(found, lambda key: scans.started_of(found[key]))]

    def type(self, name: str, text: str) -> None:
        notes, found = self.notes()
        shown = notes.texts(found, lambda key: scans.started_of(found[key]))
        scan = next(scan for scan in found.values() if name == (scan.scan_id or scan.path))
        self.assertEqual(notes.type(scan, text, shown.get(scan.key, "")), "")
        self.assertTrue(notes.write())

    def test_every_text_is_a_scan_id(self) -> None:
        names = ["12", "0012", "1E5", "=Co", "3-4", "MAR1", "+1", "TRUE", "Co, Fe; \"L3\"", "Å 5 µm", "co", "CO x", "@a"]
        names = [name for name in names if os.name != "nt" or '"' not in name]
        for at, name in enumerate(names):
            self.save(f"{name}_1.tif", at)
        self.read_with("{name}_{number}")
        for name in names:
            self.type(name, f"on {name}")
        self.assertEqual(self.texts(), {name: f"on {name}" for name in names})
        cells = [line[1] for line in lines(self.file.read_bytes())[1:]]
        self.assertEqual(cells, [f"\t{name}" for name in names])  # by which it stays a text to Excel
        self.local.path.unlink()
        self.assertEqual(self.texts(), {name: f"on {name}" for name in names})  # from the folder alone

    def test_what_excel_makes_of_it(self) -> None:
        """Somebody took the tab away: 0012 is found as 12 in its folder, a day
        by the time of the scan. And a new note goes into the same line."""
        self.save("a/0012_1.tif")
        self.save("a/3-4_1.tif", 5)
        self.read_with("{name}_{number}")
        self.type("0012", "good")
        self.type("3-4", "bad")
        raw = self.file.read_bytes().replace(b"\t0012", b"12").replace(b"\t3-4", b"03. Apr")
        self.file.write_bytes(raw)
        self.assertEqual(self.texts(), {"0012": "good", "3-4": "bad"})
        self.assertEqual((self.nowhere(), self.file.read_bytes()), ([], raw))  # nothing was gone
        self.type("0012", "very good")
        self.type("3-4", "")
        self.assertEqual([line[1:3] + line[5:6] for line in lines(self.file.read_bytes())[1:]], [["\t0012", "a", "very good"]])

    def test_a_scan_of_the_same_name_elsewhere_has_no_note(self) -> None:
        self.save("a/run1_1.tif")
        self.save("b/run1_1.tif", 9)
        for pattern in ("run{scan}_{number}", "{name}_{number}"):
            found = self.read_with(pattern)
            self.file.unlink(missing_ok=True)
            self.local.path.unlink(missing_ok=True)
            name = next(iter(found))
            notes, by_key = self.notes()
            notes.type(next(scan for scan in by_key.values() if scan.path == "a"), "good", "")
            notes.write()
            moved = {key: scan for key, scan in by_key.items() if scan.path == "b"}
            self.assertEqual(notes.texts(moved, lambda key: scans.started_of(moved[key])), {}, name)

    def test_a_renamed_folder(self) -> None:
        self.save("Co film/a1.tif")
        self.save("Co film/a2.tif", 1)
        self.read_with(folders=True)
        self.type("Co film", "good")
        (self.root / "Co film").rename(self.root / "Co film 5 nm")
        self.assertEqual(self.texts(), {"Co film 5 nm": "good"})
        self.type("Co film 5 nm", "very good")
        self.assertEqual(len(lines(self.file.read_bytes())), 2)

    def test_notes_when_the_settings_change_and_change_back(self) -> None:
        scan_files(self.root / "a", "0390", 3)
        self.save("a/over 1.tif", 50)
        self.save("a/over 2.tif", 51)
        without = Rules(folders=False)
        self.finder = Finder(str(self.root), without, clock=self.clock)
        self.type("0390", "a scan")
        self.type("a/over 1.tif", "an image")
        # The same scan, whose ScanID is a text now.
        self.read_with("{date}_{time}-{session}-{name}", folders=True)
        self.assertEqual(self.texts(), {"0390": "a scan"})
        self.assertEqual(self.nowhere(), ["an image"])  # told: it is on an image in a scan
        self.type("0390", "a good scan")
        self.type("a", "a folder")
        self.finder = Finder(str(self.root), without, clock=self.clock)
        self.assertEqual(self.texts(), {"0390": "a good scan", "a/over 1.tif": "an image"})
        self.assertEqual(self.nowhere(), ["a folder"])
        self.assertEqual(len(lines(self.file.read_bytes())), 4)
        self.read_with(folders=True)
        self.assertEqual(self.texts(), {"a": "a folder", "a/over 1.tif": "an image"})  # the three of 0390 are its series

    def test_notes_when_a_folder_is_a_scan_no_longer(self) -> None:
        """They are told, and there again when it is one again."""
        self.read_with(folders=True)
        self.save("a/scan1.tif")
        self.type("a", "good")
        for number in range(2, 5):
            self.save(f"a/scan{number}.tif", number)
        self.assertEqual((self.texts(), self.nowhere()), ({"a": "good"}, []))
        (self.root / "a" / "analysis").mkdir()
        self.assertEqual((self.texts(), self.nowhere()), ({}, ["good"]))
        self.type("a/scan3.tif", "sharp")
        self.save("over.tif", 3)  # of the same second: it gets neither
        (self.root / "a" / "analysis").rmdir()
        self.assertEqual((self.texts(), self.nowhere()), ({"a": "good"}, ["sharp"]))
        self.type("a", "very good")
        self.assertEqual(sorted(line[5] for line in lines(self.file.read_bytes())[1:]), ["sharp", "very good"])

    def test_a_folder_with_the_old_name_of_another(self) -> None:
        """The series was put aside, and a new one begun: each has its own note."""
        self.save("Co/scan1.tif")
        self.save("Co/scan2.tif", 1)
        self.read_with(folders=True)
        self.type("Co", "bad focus")
        (self.root / "Co").rename(self.root / "Co first")
        self.assertEqual(self.texts(), {"Co first": "bad focus"})
        self.save("Co/scan1.tif", 9)
        self.assertEqual(self.texts(), {"Co first": "bad focus"})
        self.type("Co", "sharp")
        self.assertEqual((self.texts(), self.nowhere()), ({"Co first": "bad focus", "Co": "sharp"}, []))
        self.assertEqual(self.texts(), {"Co first": "bad focus", "Co": "sharp"})
        self.local.path.unlink()
        self.assertEqual(self.texts(), {"Co first": "bad focus", "Co": "sharp"})  # from the folder alone
        self.type("Co", "")
        self.type("Co first", "bad")
        self.assertEqual([self.texts(), self.texts()], [{"Co first": "bad"}] * 2)  # nothing is put back on the new one

    def test_a_scan_in_a_folder_with_the_old_name_of_another(self) -> None:
        """The same where the file names say the scans, without a session."""
        def shown() -> dict[str, tuple[str, str]]:
            notes, found = self.notes()
            which = list(found), lambda key: scans.started_of(found[key])
            texts, marks = notes.texts(*which), notes.marks.texts(*which)
            self.assertEqual(notes.of_nothing(*which), [])
            return {key[0]: (texts.get(key, ""), marks.get(key, "")) for key in {*texts, *marks}}

        def type_on(path: str, text: str, star: bool = False) -> None:
            notes, found = self.notes()
            texts = notes.texts(found, lambda key: scans.started_of(found[key]))
            scan = next(scan for scan in found.values() if scan.path == path)
            notes.type(scan, text, texts.get(scan.key, ""))
            if star:
                notes.mark([(scan, "", "")], True)
            self.assertTrue(notes.write())

        for name, pattern in (("Co", "{name}_{number}"), ("run1", "run{scan}_{number}")):
            with self.subTest(pattern=pattern):
                self.file.unlink(missing_ok=True)
                self.local.path.unlink(missing_ok=True)
                today, first = f"today {name}", f"{name} first"
                self.save(f"{today}/{name}_1.tif")
                self.save(f"{today}/{name}_2.tif", 1)
                self.read_with(pattern)
                type_on(today, "bad focus", star=True)
                (self.root / today).rename(self.root / first)
                self.assertEqual(shown(), {first: ("bad focus", "yes")})
                self.save(f"{today}/{name}_1.tif", 9)
                self.assertEqual(shown(), {first: ("bad focus", "yes")})
                type_on(today, "sharp")
                right = {first: ("bad focus", "yes"), today: ("sharp", "")}
                self.assertEqual([shown(), shown()], [right] * 2)
                self.local.path.unlink()
                self.assertEqual(shown(), right)  # from the folder alone

    def test_the_first_image_of_a_scan_is_put_elsewhere(self) -> None:
        """The note stays with the scan, though its time goes with that image."""
        for number in range(3):
            self.save(f"today/Co_{number}.tif", number)
        self.read_with("{name}_{number}")
        self.type("Co", "good")
        (self.root / "bad").mkdir()
        (self.root / "today" / "Co_0.tif").rename(self.root / "bad" / "Co_0.tif")
        notes, found = self.notes()
        texts = notes.texts(found, lambda key: scans.started_of(found[key]))
        self.assertEqual({key[0]: text for key, text in texts.items()}, {"today": "good"})

    def test_the_first_image_of_a_scan_with_a_copy(self) -> None:
        """Taken away, or saved again: the note stays, though the copy has the
        time of the note now."""
        for number in range(3):
            self.save(f"today/Co_{number}.tif", number)
        self.read_with("{name}_{number}")
        self.type("Co", "good")
        shutil.copytree(self.root / "today", self.root / "backup")  # with the times

        def shown() -> dict[str, str]:
            notes, found = self.notes()
            texts = notes.texts(found, lambda key: scans.started_of(found[key]))
            return {key[0]: text for key, text in texts.items()}

        self.assertEqual(shown(), {"today": "good"})
        self.save("today/Co_0.tif", 50)
        self.assertEqual(shown(), {"today": "good"})
        (self.root / "today" / "Co_0.tif").unlink()
        self.assertEqual(shown(), {"today": "good"})
        notes, found = self.notes()
        shown_first = notes.texts(found, lambda key: scans.started_of(found[key]))
        scan = next(scan for scan in found.values() if scan.path == "today")
        notes.type(scan, "very good", shown_first[scan.key])
        self.assertTrue(notes.write())
        self.assertEqual(shown(), {"today": "very good"})
        self.assertEqual(len(lines(self.file.read_bytes())), 2)

    def test_a_series_that_is_measured_downwards(self) -> None:
        """Its first image is another one each time."""
        self.read_with(folders=True)
        for at, energy in enumerate((702, 701, 700)):
            self.save(f"Co/hn={energy}.tif", at)
            self.look(30)
            if not at:
                self.type("Co", "good")
            self.assertEqual((self.texts(), self.nowhere()), ({"Co": "good"}, []))
            self.assertEqual(self.finder.look().scans[0].started, START)
        (self.root / "Co").rename(self.root / "Co first")
        self.save("Co/hn=700.tif", 9)
        self.assertEqual(self.texts(), {"Co first": "good"})

    def test_a_star_on_a_folder_that_was_renamed(self) -> None:
        self.save("Co/scan1.tif")
        self.read_with(folders=True)
        self.type("Co", "bad focus")
        (self.root / "Co").rename(self.root / "Co first")
        self.save("Co/scan1.tif", 9)
        notes, found = self.notes()
        shown = notes.texts(found, lambda key: scans.started_of(found[key]))
        notes.mark([(scan, "", shown[key]) for key, scan in found.items() if key in shown], True)
        self.assertTrue(notes.write())
        self.assertEqual([self.texts(), self.texts()], [{"Co first": "bad focus"}] * 2)

    def test_a_line_that_an_older_athina_wrote_for_the_first_image_of_a_scan(self) -> None:
        """athina 1.63 to 1.66 knows no ScanID of text: it shows the note of such a
        scan on its first image and, when the note is changed there, writes the
        line as that image's. The scan was without the note then, the old text
        came back beside the new one, and the star was told as gone."""
        for number in range(1, 4):
            self.save(f"Fe edge/img{number}.tif", number)
            self.save(f"more/Co_{number:04d}.tif", 10 + number)
        self.read_with("{name}_{number}", folders=True)
        self.type("Fe edge", "Fe L3, good")
        self.type("Co", "thin")
        notes, found = self.notes()
        shown = notes.texts(found, lambda key: scans.started_of(found[key]))
        notes.mark([(scan, "", shown[key]) for key, scan in found.items()], True)
        self.assertTrue(notes.write())
        rows = lines(self.file.read_bytes())
        self.assertEqual([row[1:3] for row in rows[1:]], [["\tFe edge", "Fe edge"], ["\tCo", "more"]])
        first = {"Fe edge": "Fe edge/img1.tif", "more": "more/Co_0001.tif"}
        theirs = [rows[0], *([row[0], "", first[row[2]], row[3], "1", f"{row[5]}; drift", *row[6:]] for row in rows[1:])]
        out = io.StringIO(newline="")
        csv.writer(out).writerows(theirs)
        self.file.write_bytes(out.getvalue().encode("utf-8-sig"))
        want = {"Fe edge": "Fe L3, good; drift", "Co": "thin; drift"}
        self.assertEqual(self.texts(), want)  # changed there, not lost
        notes, found = self.notes()
        self.assertTrue(notes.write())
        self.assertEqual([one.put_back + one.gone for one in (notes, notes.marks)], [[], []])
        rows = lines(self.file.read_bytes())
        self.assertEqual(
            [[*row[1:3], *row[5:7]] for row in rows[1:]],
            [["\tFe edge", "Fe edge", "Fe L3, good; drift", "yes"], ["\tCo", "more", "thin; drift", "yes"]],
        )
        self.local.path.unlink()  # and so on a computer that has not typed them
        notes, found = self.notes()
        begun = lambda key: scans.started_of(found[key])  # noqa: E731
        self.assertEqual({found[key].scan_id: text for key, text in notes.texts(found, begun).items()}, want)
        self.assertEqual({found[key].scan_id for key in notes.marks.texts(found, begun)}, set(want))
        self.assertEqual(notes.of_nothing(found, begun) + notes.marks.of_nothing(found, begun), [])

    def test_the_star_while_a_line_is_taken_back_from_the_first_image(self) -> None:
        """See above. A further note typed before the line was written as the
        scan's again let the star be told as put back at the next look; and after
        the writing the star was missing from the list until the look after it."""
        for number in range(1, 4):
            self.save(f"Fe edge/img{number}.tif", number)
        self.read_with("{name}_{number}", folders=True)
        self.type("Fe edge", "Fe L3, good")
        notes, found = self.notes()
        [scan] = found.values()
        begun = lambda key: scans.started_of(found[key])  # noqa: E731
        notes.mark([(scan, "", "Fe L3, good")], True)
        self.assertTrue(notes.write())
        titles, row = lines(self.file.read_bytes())
        out = io.StringIO(newline="")
        csv.writer(out).writerows([titles, [row[0], "", "Fe edge/img1.tif", row[3], "1", f"{row[5]}; drift", *row[6:]]])
        self.file.write_bytes(out.getvalue().encode("utf-8-sig"))  # (as athina 1.66 writes it)
        notes.read()
        shown = notes.texts(found, begun)
        self.assertEqual(shown, {scan.key: "Fe L3, good; drift"})
        self.assertEqual(notes.type(scan, "Fe L3, good; drift; again", shown[scan.key]), "")
        notes.read()  # one more look before it is written: the file is open in Excel, say
        self.assertEqual([one.put_back + one.gone for one in (notes, notes.marks)], [[], []])
        self.assertTrue(notes.write())
        self.assertEqual(notes.texts(found, begun), {scan.key: "Fe L3, good; drift; again"})
        self.assertEqual(notes.marks.texts(found, begun), {scan.key: "yes"})  # at once, without another look
        self.assertEqual([one.marked for one in notes.all()], [True])
        rows = lines(self.file.read_bytes())
        self.assertEqual(
            [[*row[1:3], *row[5:7]] for row in rows[1:]], [["\tFe edge", "Fe edge", "Fe L3, good; drift; again", "yes"]]
        )
        notes.read()
        self.assertEqual([one.put_back + one.gone for one in (notes, notes.marks)], [[], []])
        self.assertEqual(notes.marks.texts(found, begun), {scan.key: "yes"})
        # A note of semicolons alone says nothing by which another text could go on from it.
        self.assertEqual([scans._goes_on(text, ";") for text in ("thin", "; thin", ";")], [False, True, True])

    def test_a_copy_of_a_folder(self) -> None:
        """Its note does not go to the other when it is a scan no longer."""
        for folder in ("Co", "Co copy"):
            self.save(f"{folder}/scan1.tif")
        self.read_with(folders=True)
        self.type("Co copy", "drift corrected")
        (self.root / "Co copy" / "analysis").mkdir()
        self.assertEqual((self.texts(), self.nowhere()), ({}, ["drift corrected"]))

    def test_a_note_in_a_folder_with_an_umlaut(self) -> None:
        """A Mac can have it in two signs, and the table has it in one."""
        self.save("Gru\u0308n/scan1.tif")
        self.save("Gru\u0308n/over.tif", 1)
        self.read_with(folders=True)
        self.type("Gru\u0308n/scan1.tif", "the first")
        self.save("Gru\u0308n/scan2.tif", 2)
        later_than_before(self.root / "Gru\u0308n")
        notes, found = self.notes()
        self.assertEqual([notes.is_in_a_scan(note) for note in notes.of_nothing(found)], [True])

    def test_files_of_one_second(self) -> None:
        """Copied, they can all have one time. A note on an image that is part of
        a scan now went to the only other image of that second, and one on a scan
        that is none now to another scan."""
        for name in ("Co_1.tif", "Co_2.tif", "over.tif"):
            self.save(name)
        self.read_with()
        self.type("Co_1.tif", "on Co")
        self.read_with("{name}_{number}")
        self.assertEqual((self.texts(), self.nowhere()), ({}, ["on Co"]))
        self.save("Fe 1.tif")
        self.type("Co", "the scan Co")
        self.read_with("{name} {number}")
        self.assertEqual((self.texts(), self.nowhere()), ({"Co_1.tif": "on Co"}, ["the scan Co"]))
        self.read_with("{name}_{number}")
        self.assertEqual((self.texts(), self.nowhere()), ({"Co": "the scan Co"}, ["on Co"]))

    def test_an_older_athina_leaves_the_waiting_ones_alone(self) -> None:
        """It takes such a ScanID for none, and would put two notes into one."""
        self.save("Co_1.tif")
        self.read_with("{name}_{number}")
        notes, found = self.notes()
        [scan] = found.values()
        notes.type(scan, "good", "")
        [waiting] = self.local.of(str(self.root))
        self.assertEqual((waiting.state, waiting.is_text), ("", True))
        self.assertNotIn(lines(self.local.path.read_bytes())[1][COLUMNS_THERE.index("State")], ("", IN_THE_FOLDER))
        notes.write()
        [kept] = self.local.of(str(self.root))
        self.assertEqual((kept.state, kept.text), (IN_THE_FOLDER, "good"))

    def test_a_word_beside_an_image_is_no_scan_id(self) -> None:
        self.save("over.tif")
        self.look()
        self.file.write_text("Session,ScanID,Path,Started,Files,Notes\n,overview,over.tif,,1,good\n", "utf-8")
        self.assertEqual(self.texts(), {"over.tif": "good"})


class Person:
    """An athina with the list that it has found last."""

    def __init__(self, case: OtherNamesCase, home: str) -> None:
        self.case = case
        self.notes = Notes(str(case.root), LocalNotes(case.root.parent / home / NOTES_NAME), case.finder.rules)
        self.look()

    def look(self) -> Person:
        rules = self.case.finder.rules
        found = Finder(str(self.case.root), rules, clock=self.case.clock).look(everything=True).scans
        self.found = {scan.key: scan for scan in found}
        self.notes.read()
        self.notes.set_series(self.found.values())
        self.show()
        return self

    def show(self) -> None:
        which = list(self.found), lambda key: scans.started_of(self.found[key])
        self.texts, self.marks = self.notes.texts(*which), self.notes.marks.texts(*which)
        self.on_no_row = [note.text for note in self.notes.of_nothing(*which)]

    def shown(self) -> dict[str, str]:
        """By the path; "*" is the star."""
        starred = {key: " *" if mark == "yes" else "" for key, mark in self.marks.items()}
        found = {key[0]: self.texts.get(key, "") + starred.get(key, "") for key in {*self.texts, *starred}}
        return {path: text for path, text in found.items() if text}

    def scan(self, path: str) -> Scan:
        return next(scan for scan in self.found.values() if scan.path == path)

    def type(self, path: str, text: str, *, write: bool = True) -> None:
        scan = self.scan(path)
        self.case.assertEqual(self.notes.type(scan, text, self.texts.get(scan.key, "")), "")
        self.written() if write else self.show()

    def star(self, path: str, on: bool = True) -> None:
        scan = self.scan(path)
        self.notes.mark([(scan, self.marks.get(scan.key, ""), self.texts.get(scan.key, ""))], on)
        self.written()

    def written(self) -> None:
        self.case.assertTrue(self.notes.write(), self.notes.problem)
        self.show()


class OtherClocksTests(OtherNamesCase):
    """The notes of a measurement are read at home, where the clocks are others:
    the time of a file, by which athina knows a renamed one, is then written
    otherwise."""

    def setUp(self) -> None:
        super().setUp()
        self.save("overview.tif", 0)
        self.save("dark.tif", 60)
        self.save("bright.tif", -60)
        self.save("Fe/one.tif", 7)
        self.read_with("{name}_{number}")
        self.file = self.root / NOTES_NAME

    def rename(self) -> None:
        os.rename(self.root / "overview.tif", self.root / "sample 1.tif")
        os.rename(self.root / "Fe", self.root / "Fe edge")
        self.save("overview.tif", 33)

    def written_there(self, hours: int) -> None:
        """The table as a computer has written it whose clock is so many hours ahead of this one."""
        there = timezone(START.astimezone().utcoffset() + timedelta(hours=hours))
        rows = [COLUMNS] + [
            ("", "", path, f"\t{when.astimezone(there):%Y-%m-%d %H:%M:%S}", "1", text, "",
             "\t" + when.astimezone(there).isoformat()[19:])
            for path, when, text in (
                ("overview.tif", START, "domains"), ("Fe/one.tif", START + timedelta(minutes=7), "edge"),
            )
        ]
        out = io.StringIO(newline="")
        csv.writer(out).writerows(rows)
        self.file.write_bytes(out.getvalue().encode("utf-8-sig"))

    def test_a_note_from_another_clock_stays_on_its_image(self) -> None:
        for hours in (0, -1, 1, 7):
            with self.subTest(hours=hours):
                self.written_there(hours)
                person = Person(self, f"before {hours}")
                self.assertEqual((person.shown(), person.on_no_row), ({"overview.tif": "domains", "Fe/one.tif": "edge"}, []))
        self.rename()
        for hours in (0, -1, 1, 7):
            with self.subTest(hours=hours, renamed=True):
                self.written_there(hours)
                person = Person(self, f"after {hours}")
                want = {"sample 1.tif": "domains", "Fe edge/one.tif": "edge"}
                self.assertEqual((person.shown(), person.on_no_row), (want, []))
                person.type("sample 1.tif", "domains, good")  # its line, as this computer writes it
                self.assertEqual(Person(self, f"other {hours}").shown(), {**want, "sample 1.tif": "domains, good"})
                self.assertEqual(len(lines(self.file.read_bytes())), 3)

    @unittest.skipUnless(hasattr(time, "tzset"), "the clock of Windows cannot be set for one program")
    def test_a_note_typed_before_a_journey(self) -> None:
        def travel(zone: str | None) -> None:
            os.environ.pop("TZ", None)
            if zone is not None:
                os.environ["TZ"] = zone
            time.tzset()

        self.addCleanup(travel, os.environ.get("TZ"))
        travel("CET-1CEST,M3.5.0,M10.5.0/3")
        person = Person(self, "laptop")
        person.type("overview.tif", "domains")
        person.type("Fe/one.tif", "edge", write=False)  # it waits on this computer
        self.rename()
        travel("EET-2EEST,M3.5.0/3,M10.5.0/4")
        person = Person(self, "laptop")
        self.assertEqual((person.shown(), person.on_no_row), ({"sample 1.tif": "domains", "Fe edge/one.tif": "edge"}, []))

    def test_a_table_from_before_gets_the_offset_with_a_new_note(self) -> None:
        old = ",".join(COLUMNS[:-1]) + f"\r\n,,dark.tif,\t{START + timedelta(hours=1):%Y-%m-%d %H:%M:%S},1,dark,\r\n"
        self.file.write_text(old, "utf-8-sig", newline="")
        Person(self, "here").type("overview.tif", "domains")
        titles, dark, new = lines(self.file.read_bytes())
        self.assertEqual((titles, dark[:6]), (list(COLUMNS), lines(old.encode())[1][:6]))
        self.assertEqual(new[-1].strip(), START.astimezone().isoformat()[19:])
        # One of somebody's own, without the times, stays as it is.
        self.file.write_text("ScanID,Path,Notes\r\n,dark.tif,dark\r\n", "utf-8", newline="")
        Person(self, "there").type("overview.tif", "domains")
        self.assertEqual(lines(self.file.read_bytes())[0], ["ScanID", "Path", "Notes", "Session"])

    def test_what_a_person_wrote_for_the_offset(self) -> None:
        for offset in ("", "x", "+2", "+99:00"):
            with self.subTest(offset=offset):
                line = f"\r\n,,overview.tif,\t{START:%Y-%m-%d %H:%M:%S},1,domains,,{offset}\r\n"
                self.file.write_text(",".join(COLUMNS) + line, "utf-8", newline="")
                self.assertEqual(Person(self, f"by hand {offset[1:3]}").shown(), {"overview.tif": "domains"})


class SeveralWritersTests(OtherNamesCase):
    """Notes and stars where folders are renamed and copied, and others write."""

    PLACES = (("today", "Fe film", "backup"), ("today/over view.tif", "Fe film/over view.tif", "backup/over view.tif"))

    def setUp(self) -> None:
        super().setUp()
        self.new_one()
        self.read_with("{name}_{number}")

    def new_one(self, minutes: float = 0.0) -> None:
        """A scan and a single image."""
        for number in range(2):
            self.save(f"today/Co_{number}.tif", minutes + number)
        self.save("today/over view.tif", minutes + 5)

    def again(self) -> None:
        """Another folder, for the next case."""
        shutil.rmtree(self.root)
        self.root.mkdir()
        self.new_one()

    def _only_here(self, path: Path, change, real=scans.rewrite) -> bytes:
        """The folder is protected, this computer is not."""
        if path == self.root / NOTES_NAME:
            raise PermissionError(errno.EACCES, "Permission denied")
        return real(path, change)

    def everybody_sees(self, right: dict[str, str], *persons: Person) -> None:
        for person in persons * 2:
            person.look()
            person.written()
        elsewhere = Person(self, uuid.uuid4().hex)
        self.assertEqual([person.shown() for person in (*persons, elsewhere)], [right] * (len(persons) + 1))

    def test_the_other_athina_here_has_typed_while_a_note_was_open(self) -> None:
        """And the folder cannot be written: both texts stay, also when this one
        has looked, or has tried to write, before Return is pressed."""
        for was in ("", "Fe"):
            for between in (Notes.read, Notes.write):
                with self.subTest(was=was, between=between.__name__):
                    self.again()
                    home = uuid.uuid4().hex
                    one = Person(self, home)
                    if was:
                        one.type("today", was)
                    two = Person(self, home)
                    two.type("today", f"{was}; drift".strip("; "), write=False)
                    with patch("pyathina.scans.rewrite", self._only_here):
                        between(one.notes)
                        one.type("today", f"{was}; sharp".strip("; "), write=False)
                    self.assertEqual([note.text for note in one.notes.kept_both], [f"{was}; drift; sharp".strip("; ")])
                    one.written()
                    self.everybody_sees({"today": f"{was}; drift; sharp".strip("; ")}, one, two)

    def test_a_note_on_the_row_from_before_a_renaming_with_a_new_one_there(self) -> None:
        """Somebody else has noted the renamed one: both notes are on that, and
        none is on what has its old name now."""
        for today, renamed, _backup in self.PLACES:
            for typed in ("before", "after"):
                with self.subTest(today, typed=typed):
                    self.again()
                    one, two = Person(self, uuid.uuid4().hex), Person(self, uuid.uuid4().hex)
                    if typed == "before":  # and it waits for the drive
                        two.type(today, "drift", write=False)
                    (self.root / "today").rename(self.root / "Fe film")
                    self.new_one(300)
                    one.look().type(renamed, "good")
                    if typed == "before":
                        two.look().written()
                    else:
                        two.type(today, "drift")
                    self.everybody_sees({renamed: "good; drift"}, one, two)

    def test_a_note_waits_and_a_new_one_of_the_old_name_is_noted(self) -> None:
        """Each keeps its own note, whether the list was drawn anew or not."""
        for today, renamed, _backup in self.PLACES:
            for looks in (False, True):
                with self.subTest(today, looks=looks):
                    self.again()
                    one, two = Person(self, uuid.uuid4().hex), Person(self, uuid.uuid4().hex)
                    two.type(today, "first", write=False)
                    (self.root / "today").rename(self.root / "Fe film")
                    self.new_one(300)
                    one.look().type(today, "second")
                    if looks:
                        two.look()
                    two.written()
                    self.assertEqual(Person(self, uuid.uuid4().hex).shown(), {renamed: "first", today: "second"})
                    self.everybody_sees({renamed: "first", today: "second"}, one, two)

    def test_a_waiting_note_is_typed_over_on_the_renamed_one_and_the_new_one_is_noted(self) -> None:
        """What was typed over stays away: it does not join the note of what
        has the old name now."""
        for today, renamed, _backup in self.PLACES:
            with self.subTest(today):
                self.again()
                one = Person(self, uuid.uuid4().hex)
                one.type(today, "first", write=False)
                (self.root / "today").rename(self.root / "Fe film")
                self.new_one(300)
                one.look().type(renamed, "better", write=False)
                one.look().type(today, "second", write=False)
                one.written()
                self.everybody_sees({renamed: "better", today: "second"}, one)

    def test_a_note_on_a_scan_whose_first_image_was_saved_again(self) -> None:
        """Somebody has noted the copy of it, which has the old time: the notes
        stay apart."""
        one, two = Person(self, "one"), Person(self, "two")
        shutil.copytree(self.root / "today", self.root / "backup")
        one.look().type("backup", "good")
        self.save("today/Co_0.tif", 300)
        two.type("today", "drift")
        self.everybody_sees({"backup": "good", "today": "drift"}, one, two)

    def test_a_new_one_under_the_old_name_of_what_was_renamed_and_copied(self) -> None:
        """It does not get the note and the star: they are on no row, as before."""
        for today, renamed, _backup in self.PLACES:
            with self.subTest(today):
                self.again()
                one = Person(self, uuid.uuid4().hex)
                one.type(today, "first")
                one.star(today)
                (self.root / "today").rename(self.root / "Fe film")
                shutil.copytree(self.root / "Fe film", self.root / "backup")
                self.new_one(300)
                one.look()
                self.assertEqual((one.shown(), one.on_no_row), ({}, ["first"]))
                shutil.rmtree(self.root / "backup")
                self.everybody_sees({renamed: "first *"}, one)

    def test_a_new_scan_under_the_old_name_where_the_copy_has_a_note(self) -> None:
        one = Person(self, "one")
        one.type("today", "first")
        (self.root / "today").rename(self.root / "Fe film")
        shutil.copytree(self.root / "Fe film", self.root / "backup")
        one.look().type("backup", "copy")
        self.new_one(300)
        self.everybody_sees({"Fe film": "first", "backup": "copy"}, one)

    def test_a_scan_with_two_copies_whose_first_image_was_saved_again(self) -> None:
        """It keeps its note: the other images are in all three."""
        one = Person(self, "one")
        one.type("today", "good")
        for name in ("backup", "backup 2"):
            shutil.copytree(self.root / "today", self.root / name)
        self.save("today/Co_0.tif", 300)
        self.everybody_sees({"today": "good"}, one)

    def test_an_old_copy_is_saved_and_a_star_set_after_a_renaming(self) -> None:
        """The star gives the line the new path. The newer note is put back."""
        for today, renamed, _backup in self.PLACES:
            for who in ("here", "elsewhere"):
                with self.subTest(today, who=who):
                    self.again()
                    home = uuid.uuid4().hex
                    one = Person(self, home)
                    one.type(today, "good")
                    opened = (self.root / NOTES_NAME).read_bytes()  # in Excel, say
                    one.type(today, "focus is off")
                    (self.root / "today").rename(self.root / "Fe film")
                    (self.root / NOTES_NAME).write_bytes(opened)
                    one = Person(self, home)  # its first look has no list yet
                    (one if who == "here" else Person(self, uuid.uuid4().hex)).star(renamed)
                    one.look()
                    self.assertEqual([note.text for note in one.notes.put_back], ["focus is off"])
                    one.written()
                    self.everybody_sees({renamed: "focus is off *"}, one)

    def test_an_old_copy_from_before_a_note_was_changed_and_its_folder_renamed(self) -> None:
        """What the note said under the old path is known as its own, and does
        not come back beside the new text."""
        for today, renamed, _backup in self.PLACES:
            with self.subTest(today):
                self.again()
                one = Person(self, uuid.uuid4().hex)
                one.type(today, "good")
                opened = (self.root / NOTES_NAME).read_bytes()  # in Excel, say
                one.type(today, "focus is off")
                (self.root / "today").rename(self.root / "Fe film")
                one.look().type(renamed, "only the edge is sharp")
                (self.root / NOTES_NAME).write_bytes(opened)
                one.look().written()
                self.everybody_sees({renamed: "only the edge is sharp"}, one)

    def test_two_athinas_here_have_noted_a_scan_before_and_after_a_renaming(self) -> None:
        """Both notes wait: whichever of the two writes them, they are on the
        same row."""
        for today, renamed, _backup in self.PLACES:
            for old_types_first in (False, True):
                for old_writes in (False, True):
                    with self.subTest(today, old_types_first=old_types_first, old_writes=old_writes):
                        self.again()
                        home = uuid.uuid4().hex
                        old = Person(self, home)
                        (self.root / "today").rename(self.root / "Fe film")
                        new = Person(self, home)
                        some = [(new, renamed, "good"), (old, today, "drift")]
                        for person, path, text in reversed(some) if old_types_first else some:
                            person.type(path, text, write=False)
                        (old if old_writes else new).written()
                        shown = Person(self, uuid.uuid4().hex)
                        self.assertEqual(shown.on_no_row, [])
                        self.assertEqual({path: set(text.split("; ")) for path, text in shown.shown().items()}, {renamed: {"good", "drift"}})
                        self.everybody_sees(shown.shown(), old, new)

    def test_a_note_or_a_star_on_a_copy_of_what_was_renamed(self) -> None:
        """The first one keeps its own."""
        for today, renamed, backup in self.PLACES:
            for star in (False, True):
                with self.subTest(today, star=star):
                    self.again()
                    one = Person(self, uuid.uuid4().hex)
                    one.type(today, "first")
                    one.star(today)
                    (self.root / "today").rename(self.root / "Fe film")
                    shutil.copytree(self.root / "Fe film", self.root / "backup")
                    one.look()
                    self.assertEqual((one.shown(), one.on_no_row), ({}, ["first"]))  # nobody can tell
                    if star:
                        one.star(backup)
                    else:
                        one.type(backup, "copy")
                    one.look()
                    self.assertNotIn("first", one.shown()[backup])
                    self.assertIn("first", " ".join([*one.on_no_row, *one.shown().values()]))


class NotesTests(NotesCase):
    def test_a_note_is_a_line_of_a_table(self) -> None:
        self.assertFalse(self.file.exists())  # nothing is written before a note is typed
        self.type("0390", "  good, small drift \n")
        self.type("overview.dat", "where the flakes are: 5 µm, åäö")
        raw = self.file.read_bytes()
        self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))  # by which Excel knows UTF-8
        self.assertEqual(lines(raw)[0], ["Session", "ScanID", "Path", "Started", "Files", "Notes", "Marked", "UTC offset"])
        self.assertEqual(lines(raw)[1], ["20260610", "0390", "#0 XAS LH/raw", "\t2026-06-12 10:15:30", "3", "good, small drift", "", ""])
        self.assertEqual([lines(raw)[2][at] for at in (0, 1, 2, 4, 5)], ["", "", "overview.dat", "1", "where the flakes are: 5 µm, åäö"])
        self.assertEqual(self.texts(self.open()), {"0390": "good, small drift", "overview.dat": "where the flakes are: 5 µm, åäö"})
        self.assertEqual(sorted(path.name for path in self.root.iterdir()), sorted(["#0 XAS LH", "#1 XAS LV", "overview.dat", NOTES_NAME]))

    def test_a_changed_note_stays_one_line_and_an_empty_one_goes(self) -> None:
        for text in ("good", "very good", ""):
            self.type("0390", text)
            self.assertEqual(self.texts(), {"0390": text} if text else {})
        self.assertEqual(lines(self.file.read_bytes()), [list(COLUMNS)])
        self.type("0391", "")  # nothing to take out
        self.assertEqual(self.texts(self.open()), {})

    def test_a_note_that_is_none_makes_no_file(self) -> None:
        self.type("0390", "")
        self.assertFalse(self.file.exists())

    def test_notes_that_wait_for_a_folder_typed_in_another_way(self) -> None:
        self.local.keep("X:\\Data", Note("a", SESSION, "0390", text="good"))
        with patch("os.path.normcase", posixpath.normcase):
            self.assertEqual(self.local.of("x:/data"), [])
        with patch("os.path.normcase", ntpath.normcase):  # as on Windows
            self.assertEqual([note.text for note in self.local.of("x:/data")], ["good"])
            self.local.forget("x:/DATA", [key_of("a", SESSION, "0390")])
            self.assertEqual(self.local.of("X:\\Data"), [])

    def test_what_begins_like_a_formula_is_text_in_excel(self) -> None:
        for text, cell in (
            ("-5 V bias", " -5 V bias"), ("=drift?", " =drift?"), ("+10 mT", " +10 mT"), ("@home", " @home"),
            ("3/4", "\t3/4"), ("10-12", "\t10-12"), ("710.2", "\t710.2"),  # a day, to it
            ("0389", "\t0389"), ("1,5", "\t1,5"), ("1e5", "\t1e5"), ("-5", "\t-5"),  # 389, 15, 1.00E+05
            ("710.2 eV", "710.2 eV"), ("5", "5"), ("126 images", "126 images"), ("?", "?"),
        ):
            self.type("0390", text)
            self.assertEqual(lines(self.file.read_bytes())[1][5], cell)
            self.assertEqual(self.texts(self.open()), {"0390": text})

    def test_it_is_read_as_excel_saves_it(self) -> None:
        """Zeros in front gone, dates in its own way, columns moved."""
        plain = "Session;ScanID;Path;Started;Files;Notes\r\n20260610;390;#0 XAS LH/raw;12/06/2026 10:15;3;\"5 µm; \"\"good\"\"\"\r\n;;overview.dat;;1;åäö\r\n"
        with_tabs = plain.replace(";", "\t").replace("5 µm\t", "5 µm;")
        with_commas = plain.replace(";", ",").replace("5 µm,", "5 µm;")
        for name, raw in {
            "semicolons": plain.encode("utf-8-sig"), "tabs": with_tabs.encode(), "commas": with_commas.encode("utf-8-sig"),
            "Windows letters": plain.encode("cp1252"), "UTF-16": with_tabs.encode("utf-16"), "sep=": f"sep=;\r\n{plain}".encode("utf-8"),
            "sep= and its mark": f"sep=;\n{plain}".encode("utf-8-sig"), "a Mac's line ends": plain.replace("\r\n", "\r").encode(),
            "title above": f"My beamtime;;;;;\r\n\r\n{plain}".encode(), "empty lines": f"{plain};;;;;\r\n;;;;;\r\n".encode(),
        }.items():
            with self.subTest(name):
                self.file.write_bytes(raw)
                notes = self.elsewhere()
                self.assertEqual(self.texts(notes), {"0390": '5 µm; "good"', "overview.dat": "åäö"})
                self.type("0391", "new", notes=notes)
                again = self.elsewhere()
                self.assertEqual(self.texts(again), {"0390": '5 µm; "good"', "0391": "new", "overview.dat": "åäö"})
                letters = "cp1252" if name == "Windows letters" else "utf-8-sig"  # in which Excel shows it right
                written = self.file.read_bytes().decode(letters)
                self.assertEqual(written.startswith("sep=;"), name.startswith("sep"))
                delimiter = {"tabs": "\t", "UTF-16": "\t", "commas": ","}.get(name, ";")
                self.assertIn(f"ScanID{delimiter}Path", written)  # it stays as it was
                self.type("0390", "changed", notes=again)
                own = [line for line in written.splitlines() if "overview" in line]
                self.assertEqual([line for line in self.file.read_text(letters).splitlines() if "overview" in line], own)
                self.assertEqual(len([line for line in self.file.read_text(letters).splitlines() if "XAS LH/raw" in line]), 1)

    def test_the_times_are_text_to_excel(self) -> None:
        """Of a time it saves the day in its own order, and no seconds; then an
        image that was renamed was not known any more."""
        def excel_saves() -> None:
            rows = lines(self.file.read_bytes())
            for row in rows[1:]:
                for at, cell in enumerate(row):
                    if re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", cell):
                        row[at] = f"{datetime.fromisoformat(cell):%d/%m/%Y %H:%M}"
            out = io.StringIO(newline="")
            csv.writer(out).writerows(rows)
            self.file.write_text(out.getvalue(), "utf-8-sig", newline="")

        def shown() -> dict[str, str]:
            found = {scan.key: scan for scan in self.finder.look(everything=True).scans}
            texts = self.elsewhere().texts(found, lambda key: scans.started_of(found[key]))
            return {key[0]: text for key, text in texts.items()}

        self.type("overview.dat", "50 um")
        # As an athina before had written it: its lines are made so with the next note.
        self.file.write_bytes(self.file.read_bytes().replace(b"\t", b""))
        self.type("0391", "blurred")
        excel_saves()
        os.utime(self.root / "overview.dat", (1_600_000_000,) * 2)
        self.found = self.look(everything=True)
        self.type("overview.dat", "50 um, sharp")
        excel_saves()
        (self.root / "overview.dat").rename(self.root / "overview before.dat")
        self.assertEqual(shown(), {"overview before.dat": "50 um, sharp", "#1 XAS LV/raw": "blurred"})
        (self.root / "overview.dat").write_bytes(b"UKSOFT2001")
        self.assertEqual(shown(), {"overview before.dat": "50 um, sharp", "#1 XAS LV/raw": "blurred"})

    def test_what_somebody_else_wrote_stays(self) -> None:
        self.file.write_text(
            "Our notes\n\nTemperature,ScanID,Session,Notes,Path\n83 K,0390,20260610,cold,#0 XAS LH/raw\n,7,20250101,of long ago,elsewhere\n"
            "see page 12,,,,\n300 K,0391,20260610,,#1 XAS LV/raw\n", encoding="utf-8",
        )
        notes = self.open()
        self.assertEqual(self.texts(notes), {"0390": "cold"})
        self.type("0390", "cold, good", notes=notes)
        self.type("0391", "warm", notes=notes)
        self.type("overview.dat", "flakes", notes=notes)
        self.type("0390", "", notes=notes)
        self.assertEqual(lines(self.file.read_bytes()), [
            ["Our notes"], [], ["Temperature", "ScanID", "Session", "Notes", "Path"],
            ["83 K", "0390", "20260610", "", "#0 XAS LH/raw"],  # the note went, the temperature is not ours
            ["", "7", "20250101", "of long ago", "elsewhere"], ["see page 12", "", "", "", ""],
            ["300 K", "0391", "20260610", "warm", "#1 XAS LV/raw"], ["", "", "", "flakes", "overview.dat"],
        ])

    def test_another_table_of_the_same_name_stays(self) -> None:
        self.file.write_text("a,b\n1,2\n")
        notes = self.open()
        self.type("0390", "good", notes=notes)
        self.assertEqual(lines(self.file.read_bytes())[:3], [["a", "b"], ["1", "2"], list(COLUMNS)])
        self.assertEqual(self.texts(self.open()), {"0390": "good"})

    def test_a_quotation_mark_too_many(self) -> None:
        """Typed in an editor, it took the lines after it for one cell."""
        self.file.write_text('Session,ScanID,Path,Notes\n20260610,0390,#0 XAS LH/raw,"good\n20260610,0391,#1 XAS LV/raw,fine\n')
        self.assertEqual(self.texts(self.open()), {"0390": '"good', "0391": "fine"})

    def test_a_quotation_mark_too_many_beside_a_note_of_several_lines(self) -> None:
        """Only its own line is taken as it stands: a note of two lines, as Excel
        writes it after Alt+Return, was cut in two, and then written so."""
        good = '20260610,0390,#0 XAS LH/raw,"Fe L3, good\ndrift after image 2"\r\n'
        for odd in ('"thick" film', '"thick film'):
            for first in (False, True):
                rows = [good, f"20260610,0391,#1 XAS LV/raw,{odd}\r\n"]
                raw = ("Session,ScanID,Path,Notes\r\n" + "".join(rows[::-1] if first else rows)).encode()
                want = {"0390": "Fe L3, good\ndrift after image 2", "0391": odd}
                with self.subTest(odd=odd, first=first):
                    table = NotesTable(raw)
                    self.assertEqual({note.scan_id: note.text for note in table.notes()}, want)
                    self.assertEqual({note.scan_id: note.text for note in NotesTable(table.written()).notes()}, want)
        self.file.write_bytes(raw)
        notes = self.open()
        self.assertEqual(self.texts(notes), want)
        self.type("overview.dat", "flakes", notes=notes)  # and so it is written
        self.assertEqual(self.texts(self.open()), {**want, "overview.dat": "flakes"})
        self.assertIn(good.strip().encode(), self.file.read_bytes())

    def test_two_at_the_same_time(self) -> None:
        mine, theirs = self.open(), self.open()
        self.type("0391", "theirs", notes=theirs)
        self.type("0390", "mine", notes=mine)
        self.assertEqual(self.texts(self.open()), {"0390": "mine", "0391": "theirs"})
        # Both at one scan, on two computers: both texts stay, and it is told.
        other = self.elsewhere()
        self.type("0390", "mine, small drift", notes=mine)
        self.type("0390", "blurred", notes=other)
        self.assertEqual(self.texts(self.open()), {"0390": "mine, small drift; blurred", "0391": "theirs"})
        self.assertEqual([note.text for note in other.kept_both], ["mine, small drift; blurred"])
        self.assertEqual(mine.kept_both, [])

    def test_what_is_kept_of_two_texts(self) -> None:
        def after(mine: str, theirs: str, before: str = "good") -> tuple[str, bool]:
            return merged(Note("p", text=mine, before=before), theirs)

        self.assertEqual(after("very good", "good"), ("very good", False))
        self.assertEqual(after("very good", "very good"), ("very good", False))
        self.assertEqual(after("very good", ""), ("very good", False))
        self.assertEqual(after("", "good"), ("", False))
        self.assertEqual(after("", "good, blurred"), ("good, blurred", True))  # taken out here, changed there
        self.assertEqual(after("good, a drift", "good, a"), ("good, a; good, a drift", True))
        self.assertEqual(after("bad", "a", ""), ("a; bad", True))  # no word of it
        self.assertEqual(after("blurred", "bad"), ("bad; blurred", True))
        # That one stands in the other says nothing: only whole parts are the same.
        self.assertEqual(after("good", "not good", ""), ("not good; good", True))
        self.assertEqual(after("not good", "good", ""), ("good; not good", True))
        self.assertEqual(after("no need to repeat", "repeat", ""), ("repeat; no need to repeat", True))
        self.assertEqual(after("good", "blurred; good", ""), ("blurred; good", True))
        self.assertEqual(after("blurred;  good", "good", ""), ("blurred;  good", False))
        self.assertEqual(after("good; sharp", "good; a drift"), ("good; a drift; sharp", True))

    def test_it_is_written_whole_or_not_at_all(self) -> None:
        self.type("0390", "good")
        before = self.file.read_bytes()
        real = builtins.open

        def full(path, *args, **options):
            handle = real(path, *args, **options)
            if str(path).startswith(str(self.root)) and args[:1] == ("wb",):
                handle.write(b"half a")
                handle.close()
                raise OSError(errno.ENOSPC, "No space left on device")
            return handle

        self.type("0391", "blurred", write=False)
        with patch("builtins.open", full):
            self.assertFalse(self.notes.write())
        self.assertIn("No space left", self.notes.problem)
        self.assertEqual(self.file.read_bytes(), before)
        self.assertEqual([path.name for path in self.root.iterdir() if path.name.startswith(".")], [])
        self.assertEqual(self.texts(self.open()), {"0390": "good", "0391": "blurred"})  # on this computer
        self.assertTrue(self.notes.write())
        self.assertEqual(self.texts(self.open()), {"0390": "good", "0391": "blurred"})
        self.assertEqual(self.waits(), [])

    def test_written_by_somebody_else_in_the_middle(self) -> None:
        """Between the reading and the writing, several times: it is read again."""
        self.type("0390", "good")
        real, others = builtins.open, iter(["one", "two", "three"])

        def open_(path, *args, **options):
            mine = args[:1] == ("wb",) and Path(path).parent == Path(os.path.realpath(self.root))
            text = next(others, None) if mine else None
            if text is not None:  # this athina is about to write
                with patch("builtins.open", real):
                    other = self.elsewhere()
                    self.type("overview.dat", text, notes=other)
            return real(path, *args, **options)

        self.type("0391", "blurred", write=False)
        with patch("builtins.open", open_):
            self.assertTrue(self.notes.write())
        self.assertEqual(self.texts(self.open()), {"0390": "good", "0391": "blurred", "overview.dat": "three"})

    def test_written_over_at_the_last_moment(self) -> None:
        """After the last look at the file: the other athina puts its note back."""
        other = Notes(str(self.root), LocalNotes(self.root.parent / "other" / NOTES_NAME))
        real, done = os.replace, []

        def replace_(source, target) -> None:
            if Path(target).parent == Path(os.path.realpath(self.root)) and not done:
                done.append(True)
                self.type("overview.dat", "theirs", notes=other)
            real(source, target)

        self.type("0390", "good", write=False)
        with patch("os.replace", replace_):
            self.assertTrue(self.notes.write())
        self.assertEqual(self.texts(self.open()), {"0390": "good"})
        other.read()
        self.assertEqual([note.text for note in other.put_back], ["theirs"])
        self.assertTrue(other.write())
        self.assertEqual(self.texts(self.open()), {"0390": "good", "overview.dat": "theirs"})

    def together(self, one: Notes, other: Notes) -> None:
        """Both write; ``one`` has read the file before the other has written,
        and puts its own there after it."""
        real, done = os.replace, []

        def replace_(source, target) -> None:
            if Path(target).parent == Path(os.path.realpath(self.root)) and not done:
                done.append(True)
                self.assertTrue(other.write())
            real(source, target)

        with patch("os.replace", replace_):
            self.assertTrue(one.write())
        self.assertEqual(done, [True])

    def test_two_notes_on_one_scan_at_the_same_moment(self) -> None:
        """The later file took the place of the other: it was held for a change
        that somebody had made on purpose, and one note was gone."""
        for number, (before, star, more) in enumerate((("", 0, 0), ("original", 0, 0), ("original", 1, 0), ("original", 0, 1))):
            with self.subTest(before=before, star=star, more=more):
                self.file.unlink(missing_ok=True)
                one, other = (
                    Notes(str(self.root), LocalNotes(self.root.parent / f"{who}{number}" / NOTES_NAME)) for who in ("one", "other")
                )
                if before:
                    self.type("0390", before, notes=one)
                other.read()
                self.type("0390", "drift", notes=one, write=False)
                self.type("0390", "charging", notes=other, write=False)
                if star:
                    one.mark([(self.found["0390"], "", "drift")], True)
                self.together(one, other)
                rest = {"0391": "next"} if more else {}
                if more:
                    self.type("0391", "next", notes=one)
                other.read()  # a look that comes early changes nothing
                self.assertEqual(self.texts(self.elsewhere()), {"0390": "drift", **rest})
                self.assertTrue(other.was_just_written())
                self.assertTrue(other.look_again())
                self.assertEqual(self.texts(self.elsewhere()), {"0390": "drift; charging", **rest})
                self.assertEqual([note.text for note in other.kept_both], ["drift; charging"])
                for notes in (one, other, one, other):
                    self.assertTrue(notes.look_again())
                self.assertEqual(self.texts(self.elsewhere()), {"0390": "drift; charging", **rest})

    def test_three_notes_on_one_scan_at_the_same_moment(self) -> None:
        one, two, three = (Notes(str(self.root), LocalNotes(self.root.parent / who / NOTES_NAME)) for who in "abc")
        for notes, text in ((one, "A"), (two, "B"), (three, "C")):
            self.type("0390", text, notes=notes, write=False)
        other = type("Both", (), {"write": lambda _self: self.together(two, three) or True})()
        self.together(one, other)
        self.assertEqual(self.texts(self.elsewhere()), {"0390": "A"})
        for notes in (two, three, one):
            self.assertTrue(notes.look_again())
        self.assertEqual(self.texts(self.elsewhere()), {"0390": "A; B; C"})

    def test_what_is_changed_later_is_meant_so(self) -> None:
        """Also by a computer whose clock is behind: its file is older."""
        other = self.elsewhere()
        for text, now in (("drfit, blurred", "drift, blurred"), ("use for paper", "not for paper"), ("bad", "")):
            with self.subTest(text):
                self.type("0390", text)
                other.read()
                self.type("0390", now, notes=other)
                before = os.stat(self.file).st_mtime - 300
                os.utime(self.file, (before, before))
                self.notes.read()
                with patch("pyathina.scans.monotonic", lambda: time.monotonic() + 2 * Notes.AGAIN_S):
                    self.assertFalse(self.notes.was_just_written())
                    if now:
                        self.assertTrue(self.notes.look_again())
                self.assertEqual(self.texts(self.elsewhere()), {"0390": now} if now else {})
                self.file.unlink()
                self.notes, other = self.elsewhere(), self.elsewhere()

    def test_a_file_in_the_cloud_is_not_read_again(self) -> None:
        self.type("0390", "drift")
        with patch("pyathina.scans.cloud_files.is_online_only", lambda _path: True), patch.object(self.notes, "read") as read:
            self.assertTrue(self.notes.look_again())
        read.assert_not_called()

    def test_a_folder_that_cannot_be_written(self) -> None:
        self.type("0390", "good", write=False)
        with patch("pyathina.scans.rewrite", side_effect=PermissionError(errno.EACCES, "Permission denied")):
            self.assertFalse(self.notes.write())
        self.assertEqual(self.notes.problem, "this folder cannot be written")
        self.assertEqual((self.texts(), self.notes.nowhere), ({"0390": "good"}, set()))
        self.assertFalse(self.file.exists())
        later = self.open()  # the next day
        self.assertEqual(self.texts(later), {"0390": "good"})
        self.assertEqual(self.local.of("/another folder"), [])
        self.assertTrue(later.write())  # it can be written now
        self.assertEqual(self.texts(self.elsewhere()), {"0390": "good"})
        self.assertEqual((later.waiting, self.waits()), ({}, []))


class MoreNotesTests(NotesCase):
    def test_no_new_file_can_be_made_there(self) -> None:
        """Straight into the old file it would be lost with a full disk."""
        self.type("0390", "good")
        before = self.file.read_bytes()
        self.type("0391", "blurred", write=False)
        with patch("pyathina.tiff_export.can_make", return_value=False):
            self.assertFalse(self.notes.write())
        self.assertEqual((self.file.read_bytes(), self.notes.problem), (
            before, "ScanNotes.csv is protected, or open in another program" if os.name == "nt" else "this folder cannot be written",
        ))

    def test_a_note_that_can_be_kept_nowhere_is_told(self) -> None:
        with patch.object(LocalNotes, "keep_all", side_effect=OSError(errno.ENOSPC, "No space left on device")):
            self.assertEqual(self.notes.type(self.found["0390"], "good", ""), "No space left on device")
        self.assertEqual(self.notes.nowhere, {self.found["0390"].key})
        self.assertEqual(self.texts(), {"0390": "good"})
        self.assertTrue(self.notes.write())
        self.assertEqual((self.notes.nowhere, self.texts(self.open())), (set(), {"0390": "good"}))

    def test_an_old_copy_is_saved_over_the_notes(self) -> None:
        """Excel had the file open, and saves what it had read before."""
        self.type("0390", "good")
        old = self.file.read_bytes()
        self.type("0390", "good, small drift")
        self.type("0391", "blurred")
        self.file.write_bytes(old)
        self.notes.read()
        self.assertEqual([note.text for note in self.notes.put_back], ["good, small drift", "blurred"])
        self.assertEqual(self.texts(), {"0390": "good, small drift", "0391": "blurred"})
        self.assertTrue(self.notes.write())
        self.assertEqual(self.texts(self.open()), {"0390": "good, small drift", "0391": "blurred"})
        # Once: who takes a note out again means it.
        self.notes.put_back.clear()
        self.excel_saves(old)
        self.assertEqual((self.notes.put_back, self.texts()), ([], {"0390": "good"}))
        # But it is told, and what was gone is kept on this computer.
        self.assertEqual([note.text for note in self.notes.gone], ["good, small drift", "blurred"])
        kept = [note.text for note in self.local.of(str(self.root)) if note.state == scans.GONE]
        self.assertEqual(kept, ["good, small drift", "blurred"])
        self.notes.gone.clear()
        self.notes.read()
        self.assertEqual(self.notes.gone, [])  # once
        # And what somebody has changed is no old copy.
        self.type("0391", "sharp")
        self.file.write_bytes(self.file.read_bytes().replace(b"sharp", b"rather sharp"))
        self.notes.read()
        self.assertEqual((self.notes.put_back, self.notes.gone, self.texts()["0391"]), ([], [], "rather sharp"))

    def test_an_older_copy_than_the_last_one(self) -> None:
        """The note was typed in two steps, and Excel had opened the file before
        the first; or athina was closed since, or showed another folder."""
        self.type("0391", "blurred")
        old = self.file.read_bytes()
        self.type("0390", "good")
        self.type("0390", "good, but a drift after image 80")
        self.excel_saves(old)
        self.assertEqual([note.text for note in self.notes.put_back], ["good, but a drift after image 80"])
        self.assertTrue(self.notes.write())
        self.assertEqual(self.texts(self.elsewhere()), {"0390": "good, but a drift after image 80", "0391": "blurred"})
        self.type("overview.dat", "flakes")
        self.file.write_bytes(old)
        later = self.open()
        self.assertEqual([note.text for note in later.put_back], ["flakes"])  # the other was put back once
        self.assertEqual([note.text for note in later.gone], ["good, but a drift after image 80"])
        self.assertTrue(later.write())
        self.assertEqual(self.texts(self.elsewhere()), {"0391": "blurred", "overview.dat": "flakes"})

    def test_the_drive_is_asked_while_nobody_waits_for_it(self) -> None:
        """Whether a scan is still there: typing went on only when the drive had
        answered, for every note that was lost."""
        self.type("0390", "good")
        self.type("overview.dat", "flakes")
        asked, answers = threading.Event(), threading.Event()
        self.addCleanup(answers.set)

        def hangs(real):
            def ask(path, *args, **options):
                if threading.current_thread() is thread and str(path).startswith(str(self.root) + os.sep):
                    asked.set()
                    answers.wait(20)
                return real(path, *args, **options)
            return ask

        thread = threading.Thread(target=self.excel_saves, args=(b"",))
        with patch("os.listdir", hangs(os.listdir)), patch("os.stat", hangs(os.stat)):
            thread.start()
            self.assertTrue(asked.wait(10))
            typing = threading.Thread(target=self.type, args=("0390", "good, typed anew"), kwargs={"write": False})
            typing.start()
            typing.join(5)
            self.assertFalse(typing.is_alive())
            self.assertTrue(self.notes.keep_again())  # as when the window is closed
            answers.set()
            thread.join(10)
        self.assertEqual([note.text for note in self.notes.put_back], ["flakes"])
        self.assertTrue(self.notes.write())
        self.assertEqual(self.texts(self.elsewhere()), {"0390": "good, typed anew", "overview.dat": "flakes"})

    def test_letters_that_became_question_marks(self) -> None:
        """Saved in letters that have no ∥: athina still has the whole text."""
        whole = "E ∥ c, 300 K → 5 K, θ = 16°, 5 µm 👍 ok?"
        self.type("0390", whole)
        self.type("0391", "really? 5 µm")
        spoilt = self.file.read_bytes().decode("utf-8-sig").encode("cp1252", errors="replace")
        self.excel_saves(spoilt)
        self.assertEqual([(note.text, note.before) for note in self.notes.put_back], [(whole, "E ? c, 300 K ? 5 K, ? = 16°, 5 µm ? ok?")])
        self.assertTrue(self.notes.write())
        self.assertEqual(self.texts(self.elsewhere()), {"0390": whole, "0391": "really? 5 µm"})
        # Typed on before the next look: no other person's text.
        self.file.write_bytes(spoilt)
        self.type("0390", f"{whole} blurred")
        self.assertEqual((self.texts(self.elsewhere())["0390"], self.notes.kept_both), (f"{whole} blurred", []))

    def test_a_path_with_letters_that_became_question_marks(self) -> None:
        scan_files(self.root / "θ scan", "0392", 3, start=START + timedelta(minutes=9))
        self.found = self.look(everything=True)
        self.type("0392", "λ = 5")
        self.excel_saves(self.file.read_bytes().decode("utf-8-sig").encode("cp1252", errors="replace"))
        self.assertTrue(self.notes.write())
        self.assertEqual([line[2] for line in lines(self.file.read_bytes()) if line[1] == "0392"], ["θ scan"])
        self.assertEqual(self.texts(self.elsewhere())["0392"], "λ = 5")

    def test_which_texts_are_without_letters(self) -> None:
        for text, whole, expected in (
            ("? c", "∥ c", True), ("?? ok", "👍 ok", True), ("? ok", "👍 ok", True), ("? 5 µm", "θ 5 µm", True),
            ("∥ c", "∥ c", False), ("ok?", "ok?", False), ("?k", "ok", False), ("?", "", False), ("", "∥", False),
            ("? c, sharp", "∥ c", False), ("why?", "why", False), ("?" * 60, "漢" * 60, True), ("?" * 60 + "x", "👍" * 60, False),
        ):
            self.assertEqual(scans.without_letters(text, whole), expected, (text, whole))

    def test_a_scan_that_was_moved_to_another_folder(self) -> None:
        """Its note goes along and is changed there: the old one is not put back,
        neither here nor by an athina on another computer."""
        other = self.elsewhere()
        scan_files(self.root / "#0 XAS LH" / "raw", "0389", 2, start=START - timedelta(hours=1))  # the folder stays
        self.type("0390", "good", notes=other)
        self.notes.read()
        self.type("0390", "good, sharp")
        (self.root / "XAS").mkdir()
        for path in self.found["0390"].paths:
            Path(path).rename(self.root / "XAS" / os.path.basename(path))
        self.found = self.look(everything=True)
        self.notes.read()
        self.assertEqual((self.found["0390"].path, self.texts()), ("XAS", {"0390": "good, sharp"}))
        self.type("0390", "good, small drift")
        for notes in (self.notes, other, self.open()):
            notes.read()
            self.assertEqual((notes.put_back, notes.gone, notes.waiting), ([], [], {}))
        self.assertEqual([line[2:3] + line[5:6] for line in lines(self.file.read_bytes())[1:]], [["XAS", "good, small drift"]])
        self.assertEqual([(note.path, note.text) for note in self.local.of(str(self.root))], [("XAS", "good, small drift")])
        self.excel_saves(b"")  # lost there, it is put back there
        self.assertEqual([(note.path, note.text) for note in self.notes.put_back], [("XAS", "good, small drift")])

    def _next_look(self, *some: Notes) -> None:
        """What the window does at a look, with each of these athinas."""
        self.found = self.look(everything=True)
        started = {scan.key: scans.started_of(scan) for scan in self.found.values()}
        for notes in some or (self.notes,):
            notes.read()
            notes.texts(started, started.get)

    def _told(self, notes: Notes | None = None) -> tuple[dict[str, str], int]:
        """The notes of the list, and how many were put back."""
        started = {scan.key: scans.started_of(scan) for scan in self.found.values()}
        texts = (notes or self.notes).texts(started, started.get)
        return {name: texts[scan.key] for name, scan in self.found.items() if scan.key in texts}, len(self.notes.put_back)

    def test_an_old_copy_after_a_scan_was_moved(self) -> None:
        """Its note is on no other line: it is put back, wherever the scan is now."""
        for stays in (True, False):  # the folder it was in
            for changed in (False, True):  # the note, after the move
                with self.subTest(stays=stays, changed=changed):
                    here, there = self.root / f"today {stays}{changed}", self.root / f"XAS {stays}{changed}"
                    number = f"04{int(stays)}{int(changed)}"
                    files = scan_files(here, number, 2, start=START + timedelta(hours=1))
                    if stays:
                        scan_files(here, "0389", 2, start=START - timedelta(hours=1))
                    self._next_look()
                    before = self.file.read_bytes() if self.file.exists() else b""
                    self.type(number, "good")
                    there.mkdir()
                    for path in files:
                        path.rename(there / path.name)
                    if not stays:
                        here.rmdir()
                    self._next_look()
                    expected = "good"
                    if changed:
                        before, expected = self.file.read_bytes(), "good, small drift"
                        self.type(number, expected)
                    self.excel_saves(before)
                    self.assertEqual(self._told(), ({**self._told()[0], number: expected}, 1))
                    self.assertTrue(self.notes.write())
                    self.notes.put_back.clear()
                    self._next_look()
                    self.assertEqual((self._told()[0][number], self._told()[1], self.notes.gone), (expected, 0, []))
                    self.assertEqual([line[5] for line in lines(self.file.read_bytes()) if line[1] == number], [expected])

    def test_an_old_copy_after_an_image_was_renamed(self) -> None:
        """Also when another image has its old name by now, with its own note."""
        def save(time: float) -> None:
            (self.root / "overview.dat").write_bytes(b"UKSOFT2001")
            os.utime(self.root / "overview.dat", (time, time))

        save(1.7e9)
        self._next_look()
        self.type("overview.dat", "flakes")
        before = self.file.read_bytes()
        (self.root / "overview.dat").rename(self.root / "overview 1.dat")
        self._next_look()
        self.excel_saves(b"")
        self.assertEqual(self._told(), ({"overview 1.dat": "flakes"}, 1))
        self.assertTrue(self.notes.write())
        save(1.7e9 + 600)
        self._next_look()
        self.type("overview.dat", "folds")
        self.excel_saves(before)
        both = {"overview 1.dat": "flakes", "overview.dat": "folds"}
        self.assertEqual(self._told(), (both, 2))
        self.assertTrue(self.notes.write())
        self._next_look()
        self.assertEqual(self._told(), (both, 2))
        other = self.elsewhere()
        self.assertEqual(self._told(other)[0], both)

    def test_a_copy_of_a_scan_with_the_same_note(self) -> None:
        """Each has its own line, also after one was lost."""
        for folder in ("a", "b"):
            scan_files(self.root / folder, "0395", 2, start=START + timedelta(hours=1))
        for typed in (False, True):  # before the next look
            with self.subTest(typed=typed):
                notes = Notes(str(self.root), LocalNotes(self.root.parent / f"{typed}.csv"))
                self.file.unlink(missing_ok=True)
                notes.read()
                one, two = [scan for scan in self.finder.look(everything=True).scans if scan.scan_id == "0395"]
                keys = [one.key, two.key]
                notes.texts(keys)
                notes.type(one, "good", "")
                self.assertTrue(notes.write())
                before = self.file.read_bytes()
                notes.type(two, "good", "")
                self.assertTrue(notes.write())
                self.file.write_bytes(before)
                if typed:
                    notes.type(two, "best", "good")
                notes.read()
                self.assertTrue(notes.write())
                notes.read()
                self.assertEqual(notes.texts(keys), {one.key: "good", two.key: "best" if typed else "good"})
                self.assertEqual((len(notes.put_back), len(lines(self.file.read_bytes()))), (int(not typed), 3))

    def test_a_note_is_typed_while_many_are_put_back(self) -> None:
        """It waited for all of them: with hundreds that took seconds."""
        for number in range(12):
            scan_files(self.root / "many", f"05{number:02d}", 1, start=START + timedelta(hours=1, minutes=number))
        self._next_look()
        for number in range(12):
            self.type(f"05{number:02d}", "good", write=False)
        self.assertTrue(self.notes.write())
        real, begun, kept, held = LocalNotes.keep_all, threading.Event(), [], []

        def keep(local, folder, notes):
            if threading.current_thread() is thread:
                kept.extend(note.text for note, _own in notes)
                begun.set()
                time.sleep(0.05)
            return real(local, folder, notes)

        def lost(table, look_for=self.notes._lost):
            held.append(self.notes._memory.locked())
            return look_for(table)

        thread = threading.Thread(target=self.excel_saves, args=(b"",))
        with patch.object(LocalNotes, "keep_all", keep), patch.object(self.notes, "_lost", lost):
            thread.start()
            self.assertTrue(begun.wait(10))
            self.type("0390", "blurred", write=False)
            self.assertLess(len(kept), 12)
            thread.join(10)
        self.assertEqual((held, len(self.notes.put_back)), ([False], 12))  # nor for the search
        self.assertTrue(self.notes.write())
        self.assertEqual(len(self.texts(self.elsewhere())), 13)

    def test_a_look_with_many_notes_is_quick(self) -> None:
        """For each note it went through all lines: 2 s for 800, at every look."""
        for number in range(30):
            scan_files(self.root / "many", f"05{number:02d}", 1, start=START + timedelta(hours=1, minutes=number))
        self._next_look()
        for number in range(30):
            self.type(f"05{number:02d}", "good", write=False)
        self.assertTrue(self.notes.write())
        with patch.object(NotesTable, "note", autospec=True, side_effect=NotesTable.note) as asked:
            self.notes.read()
        self.assertLessEqual(asked.call_count, 5 * 30)

    def test_typed_after_the_letters_were_lost_and_put_back(self) -> None:
        """The list still showed the question marks: it is the same line."""
        self.type("0390", "E ∥ c")
        whole = self.file.read_bytes()
        other = self.elsewhere()
        (self.root / "#0 XAS LH").rename(self.root / "XAS")
        self.found = self.look(everything=True)
        self.file.write_bytes(whole.decode("utf-8-sig").encode("cp1252", errors="replace"))
        other.read()
        self.file.write_bytes(whole)  # put back by the other athina
        self.type("0390", "E ? c, blurred", notes=other)
        self.assertEqual([line[5] for line in lines(self.file.read_bytes())[1:]], ["E ∥ c; E ? c, blurred"])

    def test_what_was_deleted_with_its_scan_does_not_come_back(self) -> None:
        self.type("overview.dat", "flakes")
        (self.root / "overview.dat").unlink()
        self.excel_saves(b"")
        self.assertEqual((self.notes.put_back, self.notes.gone, self.notes.waiting), ([], [], {}))

    def test_two_athinas_on_this_computer(self) -> None:
        """Both keep their notes in one table: neither takes the other's away."""
        one, two = self.open(), self.open()
        with patch("pyathina.scans.rewrite", self._only_here):  # the folder cannot be written
            self.type("0390", "beam dump at image 40", notes=one, write=False)
            self.type("0390", "good scan", notes=two, write=False)
            both = "beam dump at image 40; good scan"
            self.assertEqual(([note.text for note in self.waits()], [note.text for note in two.kept_both]), ([both], [both]))
            self.type("0391", "blurred", notes=two, write=False)
            self.assertFalse(two.write())
            one.read()  # its next look
            self.assertEqual(self.texts(one), {"0390": both, "0391": "blurred"})
            self.type("0390", f"{both}, repeat", notes=one, write=False)
            self.assertEqual([note.text for note in self.waits()], ["blurred", f"{both}, repeat"])  # its own text goes on
        self.assertTrue(two.write())
        self.assertTrue(one.write())
        self.assertEqual(self.waits(), [])
        self.assertIn("repeat", self.texts(self.elsewhere())["0390"])
        self.assertIn("beam dump at image 40", self.texts(self.elsewhere())["0390"])

    def test_a_note_that_the_other_athina_here_has_changed(self) -> None:
        """What this one has read of it before is not written over it."""
        for waits in ("waits", "while it is written", "written"):
            for text in ("very good", ""):
                with self.subTest(waits=waits, text=text):
                    self.file.unlink(missing_ok=True)
                    self.local.path.unlink(missing_ok=True)
                    one, two = self.open(), self.open()
                    self.type("0390", "good", notes=one, write=waits == "written")
                    two.read()
                    self.assertEqual(self.texts(two), {"0390": "good"})

                    def change_it() -> None:
                        self.assertTrue(one.write())
                        self.type("0390", text, notes=one)

                    def meanwhile(path, change, real=scans.rewrite) -> bytes:
                        if path == self.file and changes:
                            changes.pop()()
                        return real(path, change)

                    changes = [change_it]
                    if waits != "while it is written":
                        changes.pop()()
                    with patch("pyathina.scans.rewrite", meanwhile):
                        self.assertTrue(two.write())  # its look began before
                    self.assertEqual(changes, [])
                    two.read()
                    self.assertTrue(two.write())
                    right = {"0390": text} if text else {}
                    for notes in (one, two, self.elsewhere()):
                        notes.read()
                        self.assertEqual((self.texts(notes), notes.put_back, notes.kept_both), (right, [], []))

    def test_a_star_that_the_other_athina_here_has_taken_away(self) -> None:
        one, two = self.open(), self.open()
        scan = self.found["0390"]
        one.mark([(scan, "", "")], True)
        two.read()
        self.assertTrue(one.write())
        one.mark([(scan, "yes", "")], False)
        self.assertTrue(one.write())
        self.assertTrue(two.write())
        self.assertEqual(self.elsewhere().marks.texts([scan.key]), {scan.key: "no"})

    def test_what_waits_stays_when_the_table_on_this_computer_is_gone(self) -> None:
        self.type("0390", "good", write=False)
        self.local.path.unlink()
        self.notes.read()
        self.assertTrue(self.notes.write())
        self.assertEqual(self.texts(self.elsewhere()), {"0390": "good"})

    @unittest.skipIf(scans.fcntl is None, "Windows has another lock")
    def test_they_wait_for_each_other(self) -> None:
        self.type("0390", "good")
        [lock] = self.local.path.parent.glob(".*.lock")
        waits, real = threading.Event(), scans.fcntl.flock

        def flock(handle, how) -> None:
            waits.set()
            real(handle, how)

        thread = threading.Thread(target=self.notes.type, args=(self.found["0391"], "blurred", ""))
        with open(lock, "ab") as handle:
            real(handle, scans.fcntl.LOCK_EX)  # the other one is writing
            with patch.object(scans.fcntl, "flock", flock):
                thread.start()
                self.assertTrue(waits.wait(10))
                thread.join(0.1)
                self.assertTrue(thread.is_alive())
                self.assertNotIn(b"blurred", self.local.path.read_bytes())
        thread.join(10)
        self.assertFalse(thread.is_alive())
        self.assertEqual([note.text for note in self.waits()], ["blurred"])

    def _only_here(self, path, change, real=scans.rewrite) -> bytes:
        if path == self.file:
            raise PermissionError(errno.EACCES, "Permission denied")
        return real(path, change)

    def test_the_drive_goes_and_leaves_an_empty_folder(self) -> None:
        """What is written in that is out of sight as soon as the drive is back."""
        self.type("0390", "good")
        self.root.rename(self.root.with_name("elsewhere"))
        self.root.mkdir()
        (self.root / ".DS_Store").write_bytes(b"")
        self.notes.read()
        self.assertEqual((self.texts(), self.notes.put_back), ({"0390": "good"}, []))
        self.type("0391", "blurred", write=False)
        for notes in (self.notes, self.open()):  # or athina is started then
            self.assertFalse(notes.write())
            self.assertEqual(notes.problem, "the folder is empty, as if its drive were not connected")
        self.assertEqual(([note.text for note in self.waits()], self.file.exists()), (["blurred"], False))
        (self.root / ".DS_Store").unlink()
        self.root.rmdir()
        self.root.with_name("elsewhere").rename(self.root)
        self.assertTrue(self.notes.write())
        self.assertEqual(self.texts(self.elsewhere()), {"0390": "good", "0391": "blurred"})

    def test_half_a_note(self) -> None:
        """athina ends while it is typed: it is there at the next start. With Esc
        the note is as it was."""
        self.type("0390", "good")
        scan = self.found["0390"]
        self.notes.being_typed(scan, "good, but a dr", "good")
        self.notes.being_typed(scan, "good, but a drift", "good")
        self.notes.read()  # a look meanwhile
        self.assertEqual((self.texts(), self.notes.waiting), ({"0390": "good"}, {}))
        self.notes.typing_ended()
        self.assertEqual((self.texts(self.open()), self.waits()), ({"0390": "good"}, []))
        self.assertEqual([note.state for note in self.local.of(str(self.root))], [scans.IN_THE_FOLDER])
        self.notes.being_typed(scan, "good, but a drift", "good")
        later = self.open()
        self.assertEqual(self.texts(later), {"0390": "good, but a drift"})
        self.assertTrue(later.write())
        self.assertEqual(self.texts(self.elsewhere()), {"0390": "good, but a drift"})
        self.assertEqual([note.state for note in self.local.of(str(self.root))], [scans.IN_THE_FOLDER])

    def test_half_a_note_of_another_athina_that_runs(self) -> None:
        """It is that one's as long as it runs, and is taken up when it is gone."""
        scan = self.found["0390"]
        beside = self.local.path.parent

        def other() -> Notes:
            """A second athina on this computer opens the list."""
            notes = Notes(str(self.root), LocalNotes(self.local.path))
            notes.read()
            self.assertTrue(notes.write())
            return notes

        for text in ("", "drift, good"):
            with self.subTest(text=text):
                one = self.open()
                one.being_typed(scan, "dri", "")
                two = other()
                self.assertEqual((self.texts(two), self.waits(), self.file.exists()), ({}, [], False))
                if text:
                    self.type("0390", text, notes=one)
                else:
                    one.typing_ended()  # Esc
                two.read()
                right = {"0390": text} if text else {}
                self.assertEqual((self.texts(two), self.texts(other()), one.kept_both), (right, right, []))
                self.assertEqual(list(beside.glob("*.typing")) + list(beside.glob(".*.typing")), [])
        one.being_typed(self.found["0391"], "blur", "")
        [line] = [note for note in self.local.of(str(self.root)) if note.state == scans.BEING_TYPED]
        self.local.typing_ended()  # the lock goes with the athina that has it
        self.assertEqual(self.texts(other()), {"0390": "drift, good", "0391": "blur"})

    def test_the_table_on_this_computer_has_a_limit(self) -> None:
        self.type("0390", "waits", write=False)
        with patch("pyathina.scans.MOST_KEPT", 5):
            for number in range(9):
                self.local.keep("/f", Note(f"{number}.dat", text="good", state=scans.IN_THE_FOLDER))
        self.assertEqual([note.path for note in self.local.of("/f")], [f"{number}.dat" for number in range(4, 9)])
        self.assertEqual([note.text for note in self.waits()], ["waits"])

    def test_the_other_athina_here_has_changed_a_note_and_the_table_is_full(self) -> None:
        """What waits is never cut from it: missing there, it waits no longer."""
        with patch("pyathina.scans.MOST_KEPT", 2):
            for number in range(3):
                self.local.keep("/f", Note(f"{number}.dat", text="good", state=scans.IN_THE_FOLDER))
            one = self.open()
            self.type("0390", "good", notes=one, write=False)
            two = self.open()
            self.assertTrue(one.write())
            self.type("0390", "very good", notes=one)
            self.assertTrue(two.write())
            self.assertEqual((self.texts(self.elsewhere()), two.kept_both), ({"0390": "very good"}, []))

    def test_a_star_on_two_rows_of_one_scan(self) -> None:
        """Set before and after its folder was renamed, where somebody else has
        set it, too: it waits no longer once it is written."""
        old = self.found["0390"]
        (self.root / old.path).parent.rename(self.root / "Fe film")
        self.found = self.look(everything=True)
        new = self.found["0390"]
        other = self.elsewhere()
        other.mark([(new, "", "")], True)
        self.assertTrue(other.write())
        for scan, shown, on in ((old, "", True), (new, "yes", False), (new, "no", True)):
            self.notes.marks.texts([new.key])
            self.notes.mark([(scan, shown, "")], on)
        self.assertTrue(self.notes.write(), self.notes.problem)
        self.assertFalse(self.notes.waits())
        self.assertEqual([note.state for note in self.local.of_marks().of(str(self.root))], [scans.IN_THE_FOLDER])
        self.assertEqual(self.elsewhere().marks.texts([new.key]), {new.key: "yes"})

    def test_an_image_saved_again_and_the_row_of_another_of_its_time(self) -> None:
        """Both notes are written at once, each on its own image."""
        for name in ("first.dat", "second.dat"):
            (self.root / name).write_bytes(b"UKSOFT2001")
            os.utime(self.root / name, (1_600_000_000,) * 2)

        def look() -> None:
            self.found = {scan.path: scan for scan in self.finder.look(everything=True).scans}
            self.notes.texts([scan.key for scan in self.found.values()], lambda key: scans.started_of(self.found[key[0]]))

        look()
        self.type("first.dat", "good")
        second = self.found["second.dat"]
        os.utime(self.root / "first.dat", (1_600_000_500,) * 2)
        (self.root / "second.dat").unlink()
        look()
        self.notes.type(self.found["first.dat"], "sharp", "good")
        self.notes.type(second, "drift", "")
        self.assertTrue(self.notes.write(), self.notes.problem)
        self.assertEqual({line[2]: line[5] for line in lines(self.file.read_bytes())[1:]}, {"first.dat": "sharp", "second.dat": "drift"})

    def test_a_file_that_somebody_is_about_to_write(self) -> None:
        """Emptied first: replaced then, all that comes would have gone."""
        self.type("0390", "good")
        whole = self.file.read_bytes()
        self.file.write_bytes(b"")
        real, slept = time.sleep, []

        def meanwhile(seconds: float) -> None:
            slept.append(seconds)
            if len(slept) == 2:
                self.file.write_bytes(whole)
            real(0.001)

        self.type("0391", "blurred", write=False)
        with patch("pyathina.scans.time.sleep", meanwhile):
            self.assertTrue(self.notes.write())
        self.assertEqual(self.texts(self.open()), {"0390": "good", "0391": "blurred"})
        self.assertEqual(len(slept), 2)
        self.file.write_bytes(b"")  # one that stays empty
        self.type("0391", "sharp")
        self.assertEqual(self.texts(self.elsewhere()), {"0391": "sharp"})

    def test_the_notes_stay_when_the_folder_goes(self) -> None:
        self.type("0390", "good")
        self.root.rename(self.root.with_name("elsewhere"))
        self.notes.read()
        self.assertEqual(self.texts(), {"0390": "good"})
        self.type("0391", "blurred", write=False)
        self.assertFalse(self.notes.write())
        self.assertEqual((self.notes.problem, self.texts()), ("the folder is not there now", {"0390": "good", "0391": "blurred"}))
        self.root.with_name("elsewhere").rename(self.root)
        self.assertTrue(self.notes.write())
        self.assertEqual(self.texts(self.open()), {"0390": "good", "0391": "blurred"})

    def test_notes_in_the_file_of_another_folder(self) -> None:
        """Of when that was the chosen one: the list tells where."""
        self.assertEqual(self.finder.look().other_notes, [])
        self.type("0390", "good")
        self.assertEqual(self.finder.look().other_notes, [])  # its own
        above = Finder(str(self.root.parent)).look()
        self.assertIn("data", above.other_notes)
        inside = Finder(str(self.root / "#0 XAS LH")).look()
        self.assertEqual(inside.other_notes, [str(self.root)])

    def test_a_note_typed_anew_while_the_first_is_written(self) -> None:
        """Its first text in the file is no other person's."""
        self.type("0390", "good", write=False)
        real, typed = scans.rewrite, []

        def meanwhile(path, change):
            if path == self.file and not typed:
                typed.append(True)
                self.type("0390", "blurred", write=False)
            return real(path, change)

        with patch("pyathina.scans.rewrite", meanwhile):
            self.notes.write()
        self.assertEqual((self.texts(), list(self.notes.waiting)), ({"0390": "blurred"}, [self.found["0390"].key]))
        self.assertEqual([(note.text, note.before) for note in self.waits()], [("blurred", "good")])
        self.assertTrue(self.notes.write())
        self.assertEqual((self.texts(self.elsewhere()), self.notes.kept_both, self.waits()), ({"0390": "blurred"}, [], []))

    def test_a_folder_that_was_renamed_keeps_its_note(self) -> None:
        self.type("0390", "good")
        (self.root / "#0 XAS LH").rename(self.root / "#0 XAS LH, the good one")
        self.found = self.look(everything=True)
        self.assertEqual(self.texts(), {"0390": "good"})
        self.type("0390", "very good")
        [_titles, line] = lines(self.file.read_bytes())
        self.assertEqual((line[2], line[5]), ("#0 XAS LH, the good one/raw", "very good"))

    def test_typed_on_a_row_from_before_a_renaming(self) -> None:
        """Somebody else has noted the scan where it is now: both texts stay, on
        one line with the path of now, whoever writes first."""
        for looked, first in ((True, "theirs"), (False, "theirs"), (False, "mine")):
            for before in ("", "good"):
                with self.subTest(looked=looked, first=first, before=before):
                    self.file.unlink(missing_ok=True)
                    self.local.path.unlink(missing_ok=True)
                    old = self.found["0390"]
                    if before:
                        self.type("0390", before, notes=self.elsewhere())
                    mine, theirs = self.open(), self.elsewhere()
                    self.texts(mine)
                    (self.root / old.path).parent.rename(self.root / f"Fe {looked} {first} {before}")
                    self.found = self.look(everything=True)
                    self.assertNotEqual(self.found["0390"].path, old.path)
                    if looked:
                        self.texts(mine)  # the row stays while the note is open in it
                    for who in (first, "mine" if first == "theirs" else "theirs"):
                        if who == "mine":
                            mine.type(old, "drift", before)
                            self.assertTrue(mine.write(), mine.problem)
                        else:
                            self.texts(theirs)
                            theirs.type(self.found["0390"], "sharp", before)
                            self.assertTrue(theirs.write(), theirs.problem)
                    for notes in (mine, theirs, mine, theirs):  # their next looks
                        notes.read()
                        self.texts(notes)
                        self.assertTrue(notes.write())
                    [_titles, line] = lines(self.file.read_bytes())
                    both = "sharp; drift" if first == "theirs" else "drift; sharp"
                    self.assertEqual((line[2], line[5]), (self.found["0390"].path, both))
                    self.assertEqual((mine.put_back, theirs.put_back, self.waits()), ([], [], []))
                    for notes in (mine, theirs, self.elsewhere()):
                        self.assertEqual(self.texts(notes), {"0390": both})

    def test_typed_on_the_row_of_an_image_from_before_it_was_renamed(self) -> None:
        """Not where another image is of the same second: that could be it."""
        for others in (0, 1):
            with self.subTest(others=others):
                (self.root / f"first {others}.dat").write_bytes(b"UKSOFT2001")
                os.utime(self.root / f"first {others}.dat", (1_600_000_000 + others,) * 2)
                if others:
                    (self.root / "second.dat").write_bytes(b"UKSOFT2001")
                    os.utime(self.root / "second.dat", (1_600_000_000 + others,) * 2)
                now = {scan.key: scan for scan in self.finder.look(everything=True).scans}
                old = next(scan for scan in now.values() if scan.path == f"first {others}.dat")
                self.notes.texts(now, lambda key: scans.started_of(now[key]))
                (self.root / old.path).rename(self.root / f"best {others}.dat")
                now = {scan.key: scan for scan in self.finder.look(everything=True).scans}
                new = next(scan for scan in now.values() if scan.path == f"best {others}.dat")
                other = self.elsewhere()
                other.texts(now, lambda key: scans.started_of(now[key]))
                other.type(new, "sharp", "")
                self.assertTrue(other.write())
                self.notes.type(old, "drift", "")
                self.assertTrue(self.notes.write())
                texts = self.elsewhere().texts(now, lambda key: scans.started_of(now[key]))
                self.assertEqual(texts[new.key], "sharp" if others else "sharp; drift")

    def test_typed_on_a_row_from_before_a_renaming_beside_a_copy(self) -> None:
        """The copy keeps its own note, and the scan gets what was typed."""
        scan_files(self.root / "copy", "0390", 3)
        now = {scan.key: scan for scan in self.finder.look(everything=True).scans}
        old = next(scan for scan in now.values() if scan.path == "#0 XAS LH/raw")
        copy = next(scan for scan in now.values() if scan.path == "copy")
        other = self.elsewhere()
        other.texts(now)
        other.type(copy, "the copy", "")
        self.assertTrue(other.write())
        (self.root / "#0 XAS LH").rename(self.root / "Fe film")
        for looked in (False, True):
            if looked:
                now = {scan.key: scan for scan in self.finder.look(everything=True).scans}
            self.notes.texts(now)
            self.notes.type(old, f"drift {looked}", "" if not looked else "drift False")
            self.assertTrue(self.notes.write())
        texts = self.elsewhere().texts(now)
        self.assertEqual({key[0]: text for key, text in texts.items()}, {"copy": "the copy", "Fe film/raw": "drift True"})

    def test_a_copy_of_a_scan_has_a_note_of_its_own(self) -> None:
        scan_files(self.root / "copy", "0390", 3)
        self.type("0390", "good")
        scans_now = self.finder.look(everything=True).scans
        first, copy = (next(scan for scan in scans_now if scan.scan_id == "0390" and scan.path == path) for path in ("#0 XAS LH/raw", "copy"))
        self.assertEqual(self.notes.texts([first.key, copy.key]), {first.key: "good"})
        self.notes.type(copy, "the copy", "")
        self.notes.write()
        self.assertEqual(self.open().texts([first.key, copy.key]), {first.key: "good", copy.key: "the copy"})
        # Two lines of one scan, typed by hand: the first counts, here and there.
        self.file.write_text("Session,ScanID,Path,Notes\n20260610,0390,#0 XAS LH/raw,one\n20260610,390,#0 XAS LH/raw,two\n")
        notes = self.elsewhere()
        self.assertEqual(notes.texts([first.key]), {first.key: "one"})
        notes.type(first, "one, changed", "one")
        notes.write()
        self.assertEqual([line[-1] for line in lines(self.file.read_bytes())], ["Notes", "one, changed", "two"])

    def test_a_single_image_that_was_renamed_keeps_its_note(self) -> None:
        """Its time tells that it is the same. Where that is another one, or two
        could be meant, the note is shown nowhere, and it is told."""
        def notes_now() -> tuple[dict[str, str], list[str]]:
            self.found = self.look(everything=True)
            started = {scan.key: scans.started_of(scan) for scan in self.found.values()}
            texts = self.notes.texts(started, started.get)
            return (
                {name: texts[scan.key] for name, scan in self.found.items() if scan.key in texts},
                [note.path for note in self.notes.of_nothing(started, started.get)],
            )

        os.utime(self.root / "overview.dat", (1.7e9, 1.7e9))
        self.found = self.look(everything=True)
        self.type("overview.dat", "flakes")
        (self.root / "sample A").mkdir()
        (self.root / "overview.dat").rename(self.root / "sample A" / "overview.dat")
        self.assertEqual(notes_now(), ({"sample A/overview.dat": "flakes"}, []))
        (self.root / "sample A" / "overview.dat").rename(self.root / "sample A" / "flakes.dat")
        self.assertEqual(notes_now(), ({"sample A/flakes.dat": "flakes"}, []))
        self.notes.type(self.found["sample A/flakes.dat"], "flakes, 5 µm", "flakes")
        self.assertTrue(self.notes.write())
        self.assertEqual([line[2] for line in lines(self.file.read_bytes())[1:]], ["sample A/flakes.dat"])  # one line still
        (self.root / "sample A" / "copy.dat").write_bytes(b"UKSOFT2001")
        os.utime(self.root / "sample A" / "copy.dat", (1.7e9, 1.7e9))
        self.assertEqual(notes_now(), ({"sample A/flakes.dat": "flakes, 5 µm"}, []))
        (self.root / "sample A" / "flakes.dat").rename(self.root / "overview.dat")
        self.assertEqual(notes_now(), ({}, ["sample A/flakes.dat"]))  # one of two
        (self.root / "sample A" / "copy.dat").unlink()
        os.utime(self.root / "overview.dat", (1.7e9 + 60, 1.7e9 + 60))  # another image of the old name
        self.assertEqual(notes_now(), ({}, ["sample A/flakes.dat"]))

    def test_another_image_is_saved_under_the_old_name(self) -> None:
        """The note stays with the image it was written for, by its time."""
        def notes_now(notes=None) -> dict[str, str]:
            self.found = self.look(everything=True)
            started = {scan.key: scans.started_of(scan) for scan in self.found.values()}
            texts = (notes or self.notes).texts(started, started.get)
            self.assertEqual((notes or self.notes).of_nothing(started, started.get), [])
            return {name: texts[scan.key] for name, scan in self.found.items() if scan.key in texts}

        def save(name: str, time: float) -> None:
            (self.root / name).write_bytes(b"UKSOFT2001")
            os.utime(self.root / name, (time, time))

        old, new = self.root / "overview.dat", self.root / "overview 1.dat"
        for writable in (True, False):
            with self.subTest(writable=writable), patch(
                "pyathina.scans.rewrite", scans.rewrite if writable else self._only_here
            ):
                save("overview.dat", 1.7e9)
                notes_now()
                self.type("overview.dat", "flakes", write=False)
                self.assertEqual(self.notes.write(), writable)
                old.rename(new)
                self.assertEqual(notes_now(), {"overview 1.dat": "flakes"})
                save("overview.dat", 1.7e9 + 600)
                self.assertEqual(notes_now(), {"overview 1.dat": "flakes"})
                self.assertEqual(self.notes.type(self.found["overview.dat"], "folds", ""), "")
                both = {"overview 1.dat": "flakes", "overview.dat": "folds"}
                self.assertEqual(notes_now(), both)
                self.assertEqual(self.notes.write(), writable)
                self.assertEqual((notes_now(), notes_now(self.open()), self.notes.kept_both), (both, both, []))
            self.assertTrue(self.notes.write())
            self.assertEqual(notes_now(self.elsewhere()), both)
            self.assertEqual(len(lines(self.file.read_bytes())), 3)
            self.notes.read()
            self.assertEqual((self.notes.put_back, self.notes.gone), ([], []))
            save("overview.dat", 1.7e9 + 900)  # saved again in its place: it is the same image
            self.assertEqual(notes_now(), both)
            for name in both:
                self.type(name, "")
                (self.root / name).unlink()

    def test_the_renamed_image_gets_another_note(self) -> None:
        """Before anything is typed on the new one of its old name, and where the
        folder cannot be written: that one still has none."""
        os.utime(self.root / "overview.dat", (1.7e9, 1.7e9))
        self.found = self.look(everything=True)
        self.type("overview.dat", "flakes", write=False)
        (self.root / "overview.dat").rename(self.root / "overview 1.dat")
        (self.root / "overview.dat").write_bytes(b"UKSOFT2001")
        self.found = self.look(everything=True)
        started = {scan.key: scans.started_of(scan) for scan in self.found.values()}
        image = self.found["overview 1.dat"].key
        self.assertEqual(self.notes.texts(started, started.get), {image: "flakes"})
        self.notes.type(self.found["overview 1.dat"], "flakes, 5 µm", "flakes")
        self.assertEqual(self.notes.texts(started, started.get), {image: "flakes, 5 µm"})
        self.assertTrue(self.notes.write())
        self.assertEqual(self.notes.texts(started, started.get), {image: "flakes, 5 µm"})
        self.assertEqual([line[2] for line in lines(self.file.read_bytes())[1:]], ["overview 1.dat"])
        self.notes.read()
        self.assertEqual((self.notes.put_back, self.notes.waiting), ([], {}))
        self.assertEqual([note.path for note in self.local.of(str(self.root))], ["overview 1.dat"])

    def test_a_column_of_a_like_name(self) -> None:
        """"Notes 2" before "Notes" was taken for it, and written over."""
        self.type("0390", "original")
        whole = lines(self.file.read_bytes())
        for title in ("Notes 2", "Notes (β)", "ScanID 2", "Path_2"):
            for at in (0, len(whole[0])):
                with self.subTest(title=title, at=at):
                    out = io.StringIO(newline="")
                    csv.writer(out).writerows(
                        [*line[:at], title if number == 0 else "my own", *line[at:]] for number, line in enumerate(whole)
                    )
                    self.file.write_bytes(out.getvalue().encode("utf-8-sig"))
                    notes = self.elsewhere()
                    self.assertEqual(self.texts(notes), {"0390": "original"})
                    self.type("0390", "revised", notes=notes)
                    [titles, line] = lines(self.file.read_bytes())
                    self.assertEqual((line[titles.index("Notes")], line[titles.index(title)]), ("revised", "my own"))
        mark = "\ufeff".encode()
        for titles in (
            "session,scan id,PATH,Started,Files, notes ,Marked", "Session,ScanID 1,Path,Started,Files,Notes 2,Marked",
            "Session,ScanID,Path,Started,Files,1 Notes,Marked",
            *(f"{mark.decode(codec)}Session,Scan-ID,Path,Started,Files,Notes,Marked" for codec in ("cp1252", "cp1251", "cp1250")),
        ):
            table = NotesTable(f"{titles}\r\n20260610,390,a,,,good,\r\n".encode())
            self.assertEqual([(note.session, note.scan_id, note.text) for note in table.notes()], [("20260610", "390", "good")])
            self.assertEqual(table.titles[:7], titles.split(","))

    def test_a_line_in_other_letters(self) -> None:
        """A script has added one: the µ and ° of the others stay what they are."""
        self.type("0390", "10 µm, 45°")
        self.file.write_bytes(self.file.read_bytes() + "20260610,0391,#1 XAS LV/raw,,,5 µm\r\n".encode("cp1252"))
        self.notes.read()
        self.assertEqual((self.texts(), self.notes.put_back), ({"0390": "10 µm, 45°", "0391": "5 µm"}, []))
        self.type("overview.dat", "flakes, åäö")
        expected = {"0390": "10 µm, 45°", "0391": "5 µm", "overview.dat": "flakes, åäö"}
        self.assertEqual(self.texts(self.elsewhere()), expected)
        self.type("0391", "5 µm, sharp")
        self.assertEqual(lines(self.file.read_bytes())[2][5], "5 µm, sharp")  # all in UTF-8 now
        greek = "20250101,7,elsewhere,,,καλό\r\n".encode("cp1253")  # taken for others, but not written as such
        self.file.write_bytes(self.file.read_bytes() + greek)
        self.type("0391", "5 µm, blurred")
        self.assertIn(greek, self.file.read_bytes())

    def test_two_kinds_of_letters_in_the_file(self) -> None:
        """Only athina reads such a file right: it has to say so."""
        plain = "Session,ScanID,Path,Notes\r\n20260610,0390,#0 XAS LH/raw,2 µm\r\n20260610,0391,#1 XAS LV/raw,3 µm\r\n"
        for raw, text, mixed in (
            (plain.encode("cp1252"), "4 µm", False), (plain.encode("cp1252"), "Δ = 4 µm", True),
            (plain.encode("utf-8-sig"), "Δ = 4 µm", False), (plain.encode(), "Δ = 4 µm", False),
            (plain.encode("utf-16"), "Δ = 4 µm", False), (plain.replace("µ", "u").encode(), "Δ = 4 µm", False),
        ):
            with self.subTest(text=text, raw=raw[:5]):
                self.file.write_bytes(raw)
                notes = self.elsewhere()
                self.assertFalse(notes.is_mixed or notes.marks.is_mixed)
                for more in ("", " again"):  # (now the file has the mark of UTF-8)
                    self.type("0391", text + more, notes=notes)
                    self.assertEqual(notes.is_mixed, mixed)
                notes.read()
                self.assertEqual((notes.is_mixed, self.elsewhere().is_mixed), (mixed, mixed))
                self.type("0390", "sharp", notes=notes)  # the last line in the old letters
                self.assertFalse(notes.is_mixed or notes.marks.is_mixed)

    def test_the_letters_of_another_language(self) -> None:
        """Excel saves a plain CSV file in those of its computer. Whatever they
        are taken for, lines that nobody has changed keep their bytes."""
        titles = "Session;ScanID;Path;Started;Files;Notes\r\n"
        for codec, text in (("cp1253", "καλό δείγμα"), ("cp1250", "próbka źle"), ("cp1251", "образец"), ("mac_roman", "Probe für 5° gedreht")):
            with self.subTest(codec):
                raw = f"20260610;390;#0 XAS LH/raw;;3;{text}\r\n".encode(codec)
                self.file.write_bytes(titles.encode() + raw)
                notes = self.elsewhere()
                self.type("0391", "5 µm", notes=notes)
                self.assertTrue(self.file.read_bytes().startswith(titles.encode() + raw))
                self.type("overview.dat", "5 µm, Ω", notes=notes)  # not in all of them
                self.assertEqual(self.file.read_bytes().splitlines(keepends=True)[1], raw)
                notes = Notes(str(self.root), LocalNotes(self.root.parent / codec), letters=codec)
                notes.read()
                self.assertEqual(self.texts(notes)["0390"], text)
                self.assertEqual(self.texts(notes)["overview.dat"], "5 µm, Ω")

    def test_paths_as_they_come_back(self) -> None:
        for path in ("a folder ", " begins with a blank.dat", "å stored in two.dat", "-5 V.dat", "back\\slash.dat"):
            scan = Scan("/f", path, (ImageFile("x", 1, 0.0),))
            table = NotesTable()
            table.put(note_on(scan, "good"), "good")
            self.assertEqual(match([scan.key], NotesTable(table.written()).notes())[scan.key].text, "good", path)

    def test_many_threads(self) -> None:
        """Typing, writing and reading at once lose nothing."""
        names = ["0390", "0391", "overview.dat"]
        stop = threading.Event()

        def write_and_read() -> None:
            while not stop.is_set():
                self.notes.write()
                self.notes.read()

        thread = threading.Thread(target=write_and_read)
        thread.start()
        try:
            for number in range(20):
                for name in names:
                    self.type(name, f"{name} {number}", write=False)
        finally:
            stop.set()
            thread.join()
        self.assertTrue(self.notes.write())
        self.assertEqual(self.texts(self.open()), {name: f"{name} 19" for name in names})
        self.assertEqual(self.notes.kept_both, [])

    @unittest.skipIf(os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0, "permissions of a Unix user")
    def test_a_folder_of_which_only_the_owner_may_write(self) -> None:
        self.type("0390", "good")
        before = self.file.read_bytes()
        for mode, protected in ((0o555, self.root), (0o444, self.file)):
            with self.subTest(protected.name):
                old = protected.stat().st_mode
                protected.chmod(mode)
                self.addCleanup(protected.chmod, old)
                self.type("0391", "blurred", write=False)
                self.assertFalse(self.notes.write())
                self.assertEqual((self.notes.problem, self.file.read_bytes()), ("this folder cannot be written", before))
                self.assertEqual(self.texts(self.open()), {"0390": "good", "0391": "blurred"})
                protected.chmod(old)
                self.assertEqual([path.name for path in self.root.iterdir() if path.name.startswith(".")], [])

    def test_a_file_that_cannot_be_read_is_told(self) -> None:
        self.type("0390", "good")
        with patch.object(Path, "read_bytes", side_effect=PermissionError(errno.EACCES, "Permission denied")):
            self.notes.read()
        self.assertEqual((self.notes.unreadable, self.texts()), ("Permission denied", {"0390": "good"}))
        self.notes.read()
        self.assertEqual(self.notes.unreadable, "")

    def test_nothing_else_is_written_in_the_folder(self) -> None:
        def state() -> dict:
            return {
                path.relative_to(self.root).as_posix(): (path.stat().st_mtime_ns, path.read_bytes() if path.is_file() else b"")
                for path in self.root.rglob("*") if path.name != NOTES_NAME
            }

        before = state()
        for text in ("good", "very good", ""):
            self.type("0390", text)
            self.look(1, everything=True)
        after = state()
        self.assertEqual(before, after)



class MarksTests(NotesCase):
    """The star on a scan: a column of its own in the same file."""

    def seen(self, notes: Notes) -> tuple[list[Scan], dict[str, str], dict[str, str]]:
        """What the list shows after a look: the scans, the notes, the marks."""
        notes.read()
        found = {scan.key: scan for scan in self.finder.look(everything=True).scans}
        texts, marks = (
            {found[key].scan_id or found[key].path: text for key, text in one.texts(found, lambda key: scans.started_of(found[key])).items()}
            for one in (notes, notes.marks)
        )
        return {scan.scan_id or scan.path: scan for scan in found.values()}, texts, marks

    def mark(self, notes: Notes, name: str, on: bool = True) -> None:
        found, texts, marks = self.seen(notes)
        self.assertEqual(notes.mark([(found[name], marks.get(name, ""), texts.get(name, ""))], on), "")
        self.assertTrue(notes.write())

    def note(self, notes: Notes, name: str, text: str) -> None:
        found, texts, _marks = self.seen(notes)
        notes.type(found[name], text, texts.get(name, ""))
        self.assertTrue(notes.write())

    def other(self) -> Notes:
        """athina on another computer."""
        return Notes(str(self.root), LocalNotes(self.local.path.parent / "other" / NOTES_NAME))

    def cells(self, *columns: str) -> list[list[str]]:
        titles, *rest = lines(self.file.read_bytes())
        return [[line[titles.index(column)] if titles.index(column) < len(line) else "" for column in columns] for line in rest]

    def test_a_mark_with_and_without_a_note(self) -> None:
        notes = self.open()
        self.mark(notes, "0390")
        self.assertEqual(self.cells("ScanID", "Notes", "Marked"), [["0390", "", "yes"]])
        self.note(notes, "0390", "good")
        self.mark(notes, "overview.dat")
        self.assertEqual(self.cells("ScanID", "Path", "Notes", "Marked"), [
            ["0390", "#0 XAS LH/raw", "good", "yes"], ["", "overview.dat", "", "yes"],
        ])
        self.assertEqual(self.seen(self.other())[1:], ({"0390": "good"}, {"0390": "yes", "overview.dat": "yes"}))
        self.note(notes, "0390", "")
        self.assertEqual(self.seen(notes)[1:], ({}, {"0390": "yes", "overview.dat": "yes"}))
        self.mark(notes, "0390", False)
        self.assertEqual(self.seen(self.other())[2], {"0390": "no", "overview.dat": "yes"})
        self.assertEqual({note.path: (note.text, note.marked) for note in notes.all() if note.marked}, {"overview.dat": ("", True)})

    def test_set_and_cleared_before_it_was_written(self) -> None:
        notes = self.open()
        found, *_ = self.seen(notes)
        notes.mark([(found["0390"], "", "")], True)
        notes.mark([(found["0390"], "yes", "")], False)
        self.assertTrue(notes.write())
        self.assertFalse(self.file.exists())
        self.assertFalse(notes.waits())

    def test_a_file_without_the_column_stays_as_it_is_until_the_first_mark(self) -> None:
        self.file.write_text("Session,ScanID,Path,Notes,Mine\n20260610,0390,#0 XAS LH/raw,good,x\n", "utf-8")
        notes = self.open()
        self.note(notes, "0391", "dark")
        self.assertEqual(lines(self.file.read_bytes())[0], ["Session", "ScanID", "Path", "Notes", "Mine"])
        self.mark(notes, "0390")
        self.assertEqual(lines(self.file.read_bytes())[0], ["Session", "ScanID", "Path", "Notes", "Mine", "Marked"])
        self.assertEqual(self.cells("ScanID", "Notes", "Mine", "Marked"), [["0390", "good", "x", "yes"], ["0391", "dark", "", ""]])

    def test_what_a_person_writes_there(self) -> None:
        notes = self.open()
        for cell, mark in (("x", "yes"), ("★", "yes"), ("1", "yes"), ("YES", "yes"), ("No", "no"), ("0", "no"), ("FALSE", "no"), (" ", None)):
            self.file.write_text(f"Session,ScanID,Path,Notes,Marked\n20260610,390,#0 XAS LH/raw,good,{cell}\n", "utf-8")
            with self.subTest(cell):
                self.assertEqual(self.seen(notes)[1:], ({"0390": "good"}, {"0390": mark} if mark else {}))
        self.file.write_text("Session,ScanID,Path,Notes,Marked\n20260610,390,#0 XAS LH/raw,good,best!\n", "utf-8")
        self.note(notes, "0390", "very good")
        self.assertEqual(self.cells("Notes", "Marked"), [["very good", "best!"]])

    def test_a_mark_and_a_note_at_the_same_time_from_two_computers(self) -> None:
        for name in ("0390", "0391"):
            with self.subTest(name):
                here, there = self.open(), self.other()
                found, *_ = self.seen(here)
                self.seen(there)
                if name == "0391":  # with a line there already
                    self.note(here, name, "dark")
                    self.seen(there)
                here.mark([(found[name], "", "dark" if name == "0391" else "")], True)
                there.type(found[name], "good", "dark" if name == "0391" else "")
                writing = [threading.Thread(target=one.write) for one in (here, there)]
                for thread in writing:
                    thread.start()
                for thread in writing:
                    thread.join()
                for one in (here, there):  # (written over in the same moment: the next look sees it)
                    self.seen(one)
                    self.assertTrue(one.write())
                _found, texts, marks = self.seen(self.other())
                self.assertEqual((texts[name], marks[name]), ("good", "yes"))

    def test_an_old_copy_is_put_back_and_who_takes_it_away_is_heard(self) -> None:
        notes, there = self.open(), self.other()
        self.note(notes, "0390", "good")
        before = self.file.read_bytes()
        self.mark(notes, "0390")
        self.file.write_bytes(before)  # as Excel had it
        self.assertEqual(self.seen(notes)[2], {"0390": "yes"})
        self.assertEqual(len(notes.marks.put_back), 1)
        notes.write()
        self.assertEqual(self.cells("Notes", "Marked"), [["good", "yes"]])
        self.mark(there, "0390", False)
        for one in (notes, there, notes):
            self.assertEqual(self.seen(one)[2], {"0390": "no"})
            one.write()
        self.mark(notes, "0390")
        self.assertEqual(self.seen(there)[2], {"0390": "yes"})

    def test_a_folder_that_was_renamed(self) -> None:
        notes = self.open()
        self.note(notes, "0390", "good")
        self.mark(notes, "0391")
        (self.root / "#0 XAS LH").rename(self.root / "first")
        (self.root / "#1 XAS LV").rename(self.root / "second")
        self.assertEqual(self.seen(notes)[1:], ({"0390": "good"}, {"0391": "yes"}))
        self.mark(notes, "0390")  # beside its note, whose line has the old path
        self.note(notes, "0391", "dark")
        self.mark(notes, "0391", False)
        self.assertEqual(self.cells("Path", "Notes", "Marked"), [["first/raw", "good", "yes"], ["second/raw", "dark", "no"]])
        self.assertEqual(self.seen(notes)[1:], ({"0390": "good", "0391": "dark"}, {"0390": "yes", "0391": "no"}))

    def test_a_folder_that_cannot_be_written(self) -> None:
        notes = self.open()
        found, *_ = self.seen(notes)
        with patch.object(scans, "rewrite", side_effect=PermissionError(errno.EACCES, "no")) as rewrite:
            rewrite.side_effect = lambda path, change: (
                (_ for _ in ()).throw(PermissionError(errno.EACCES, "no")) if path == self.file else self.rewrite(path, change)
            )
            notes.mark([(found["0390"], "", "")], True)
            self.assertFalse(notes.write())
        self.assertTrue(notes.waits() and notes.trouble() and not notes.is_nowhere())
        again = self.open()  # athina was closed meanwhile
        self.assertEqual(self.seen(again)[2], {"0390": "yes"})
        self.assertTrue(again.write())
        self.assertEqual(self.cells("ScanID", "Marked"), [["0390", "yes"]])

    rewrite = staticmethod(scans.rewrite)

    def test_notes_and_marks_have_a_table_each_on_this_computer(self) -> None:
        """An athina without marks takes out all lines of a scan whose note is typed."""
        notes = self.open()
        self.mark(notes, "0390")
        self.assertFalse(self.local.path.exists())
        self.note(notes, "0390", "good")
        self.assertEqual(sorted(path.name for path in self.local.path.parent.glob("*.csv")), ["ScanMarks.csv", NOTES_NAME])
        self.assertNotIn(b"yes", self.local.path.read_bytes())

    def test_hundreds_at_once(self) -> None:
        """Each line is looked at a few times, not once for each scan: 1200 stars
        took 4 seconds, in which the window did not answer, and 20 to write."""
        many = [
            Scan(f"{number:04} Fe", f"{number:04} Fe", (ImageFile("a.dat", 1, 1e9 + number),), SESSION, f"{number:04}")
            for number in range(300)
        ]
        looked_at = 0
        note = NotesTable.note

        def counted(table, line):
            nonlocal looked_at
            looked_at += 1
            return note(table, line)

        with patch.object(NotesTable, "note", counted):
            for on, before in ((True, ""), (False, "yes")):
                looked_at = 0
                self.assertEqual(self.notes.mark([(scan, before, "") for scan in many], on), "")
                self.assertTrue(self.notes.write())
                self.assertLess(looked_at, 30 * len(many))
        self.assertEqual(self.cells("Marked"), [["no"]] * len(many))


if __name__ == "__main__":
    unittest.main()
