# Sphinx documentation configuration for DeepVerse 6G (1.0 Beta).

import os
import sys

package_path = os.path.abspath("../../src")
sys.path.insert(0, package_path)

project = "DeepVerse 6G"
copyright = "2025-2026, Umut Demirhan, Abdelrahman Taha, Shuaifeng Jiang, Ahmed Alkhateeb"
author = "Umut Demirhan, Abdelrahman Taha, Shuaifeng Jiang, Ahmed Alkhateeb"
release = "1.0.0b0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

templates_path = []
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

autosummary_generate = True
autodoc_member_order = "bysource"
napoleon_numpy_docstring = True
napoleon_google_docstring = False

html_theme = "furo"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_show_sphinx = False
html_show_sourcelink = False
html_theme_options = {
    "sidebar_hide_name": False,
    "navigation_with_keys": True,
    "light_css_variables": {
        "color-brand-primary": "#7f6cef",
        "color-brand-content": "#7f6cef",
    },
    "dark_css_variables": {
        "color-brand-primary": "#9386f3",
        "color-brand-content": "#9386f3",
    },
}
