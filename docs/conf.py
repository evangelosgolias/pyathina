"""Sphinx configuration for the athina documentation."""

from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

project = "athina"
author = "Evangelos Golias and athina contributors"
copyright = "2026, Evangelos Golias and athina contributors"
import pyathina  # noqa: E402

release = pyathina.__version__
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

autosummary_generate = True
autodoc_typehints = "description"
autodoc_member_order = "bysource"
napoleon_google_docstring = False
napoleon_numpy_docstring = True

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_css_files = ["css/manual.css"]
html_title = f"athina {release} manual"
html_theme_options = {
    "collapse_navigation": False,
    "navigation_depth": 4,
}

nitpicky = False


# ``.. athina-formats::`` the table of supported files, made from
# pyathina.file_formats, the one list the app reads too.
from docutils.parsers.rst import Directive  # noqa: E402
from docutils.statemachine import StringList  # noqa: E402


class AthinaFormatsTable(Directive):
    has_content = False

    def run(self):
        from pyathina.file_formats import manual_table_lines

        self.state_machine.insert_input(
            StringList(manual_table_lines(), source="pyathina/file_formats.py"),
            "pyathina/file_formats.py",
        )
        return []


def setup(app):
    app.add_directive("athina-formats", AthinaFormatsTable)
