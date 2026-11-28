"""Sphinx configuration for the pyAthina documentation."""

from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

project = "pyAthina"
author = "Evangelos Golias and pyAthina contributors"
copyright = "2026, Evangelos Golias and pyAthina contributors"
import pyAthina  # noqa: E402

release = pyAthina.__version__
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
html_title = f"pyAthina {release} manual"
html_theme_options = {
    "collapse_navigation": False,
    "navigation_depth": 4,
}

nitpicky = False
