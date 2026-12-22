"""Checks on athina's own source code."""

from __future__ import annotations

import ast
import os
import re
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "pyathina"


def _replaces_nothing(node: ast.AST, name: str) -> bool:
    """A second definition that is meant: a property's setter, getter or
    deleter, or a typing overload."""
    for decorator in getattr(node, "decorator_list", []):
        if (
            isinstance(decorator, ast.Attribute)
            and decorator.attr in {"setter", "getter", "deleter"}
            and isinstance(decorator.value, ast.Name)
            and decorator.value.id == name
        ):
            return True
        if (isinstance(decorator, ast.Name) and decorator.id == "overload") or (
            isinstance(decorator, ast.Attribute) and decorator.attr == "overload"
        ):
            return True
    return False


def shadowed_definitions(source: str, filename: str = "<source>") -> list[str]:
    """Functions and classes defined twice in one module or class body: the
    second silently replaces the first, whose callers then run code they
    were not written for."""
    found: list[str] = []

    def scan(body, where: str) -> None:
        seen: dict[str, int] = {}
        for node in body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            name = node.name
            if name in seen and name != "_" and not _replaces_nothing(node, name):
                found.append(
                    f"{filename}: {where}{name} on lines {seen[name]} and {node.lineno}"
                )
            seen[name] = node.lineno
            if isinstance(node, ast.ClassDef):
                scan(node.body, f"{where}{name}.")

    scan(ast.parse(source, filename=filename).body, "")
    return found


class SourceChecks(unittest.TestCase):
    def test_no_definition_replaces_another(self) -> None:
        found = []
        for path in sorted(PACKAGE.rglob("*.py")):
            found += shadowed_definitions(
                path.read_text(encoding="utf-8"), str(path.relative_to(PACKAGE.parent))
            )
        self.assertEqual(found, [], "\n".join(found))

    def test_main_window_parts_do_not_hide_each_other(self) -> None:
        """MainWindow takes features from mixins (pyathina/app_*.py): a
        name defined in two of them, or in one and in MainWindow, would
        silently hide the other."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from pyathina.app import MainWindow

        parts = [
            cls for cls in MainWindow.__mro__
            if cls.__module__.startswith("pyathina.")
        ]
        self.assertGreater(len(parts), 1)
        seen: dict[str, str] = {}
        found = []
        for cls in parts:
            for name in vars(cls):
                if name.startswith("__") and name.endswith("__"):
                    continue
                if name in seen:
                    found.append(f"{name}: {seen[name]} and {cls.__name__}")
                else:
                    seen[name] = cls.__name__
        self.assertEqual(found, [], "\n".join(found))

    def test_app_lists_every_part_of_the_main_window(self) -> None:
        """app.py begins with a list of the parts and what each is about:
        every file of a part is in it, and nothing else."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from pyathina import app

        parts = {
            cls.__module__.removeprefix("pyathina.") for cls in app.MainWindow.__mro__
            if cls.__module__.startswith("pyathina.app_")
        }
        self.assertEqual(set(re.findall(r"\bapp_\w+", app.__doc__)), parts)
        self.assertEqual({path.stem for path in PACKAGE.glob("app_*.py")}, parts)

    def test_no_test_makes_a_real_file_dialog(self) -> None:
        # Qt remembers its folders in the user's own settings, on a Mac
        # whatever HOME and athina's settings say: use a stand-in.
        found = [
            f"{path.name}:{node.lineno}"
            for path in sorted(Path(__file__).parent.glob("*.py"))
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, ast.Call)
            and "QFileDialog" in (getattr(node.func, "id", ""), getattr(node.func, "attr", ""))
        ]
        self.assertEqual(found, [])

    def test_the_check_finds_a_second_method(self) -> None:
        source = (
            "class A:\n"
            "    def f(self): return 1\n"
            "    @property\n"
            "    def p(self): return 1\n"
            "    @p.setter\n"
            "    def p(self, value): pass\n"
            "    def f(self): return 2\n"
        )
        self.assertEqual(
            shadowed_definitions(source, "a.py"), ["a.py: A.f on lines 2 and 7"]
        )


if __name__ == "__main__":
    unittest.main()
