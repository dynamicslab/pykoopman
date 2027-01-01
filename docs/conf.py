from __future__ import annotations

import importlib
import pathlib

author = "Shaowu Pan, Eurika Kaiser and Brian de Silva"
project = "pykoopman"  # package name

# no need to edit below this line

copyright = f"2026, {author}"

module = importlib.import_module(project)
version = release = getattr(module, "__version__")
# version = "0.0.1"

# The master toctree document.
master_doc = "index"

extensions = [
    "nbsphinx",
    "sphinx_codeautolink",
    "sphinxcontrib.apidoc",
    "sphinx.ext.autodoc",
    "sphinx.ext.viewcode",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
]

apidoc_module_dir = f"../src/{project}"
apidoc_excluded_paths = ["tests"]
apidoc_toc_file = False
# On the first API page, list the sub-packages without all of their methods.
apidoc_extra_args = ["--maxdepth", "1"]

autodoc_default_options = {"members": True}
autodoc_member_order = "bysource"
# Show the docstring of the class, which explains the method, and the one of __init__.
autoclass_content = "both"
# Show np.logspace(-3, 1, 100) in a signature, not the 100 numbers.
autodoc_preserve_defaults = True
# Many "Returns:" sections begin with the name of the value, which is not its type.
napoleon_use_rtype = False

language = "en"

here = pathlib.Path(__file__).parent

if (here / "static/custom.css").exists():

    html_static_path = ["static"]

    def setup(app):
        app.add_stylesheet("custom.css")


exclude_patterns = ["build", "_build", "Thumbs.db", ".DS_Store"]
# pygments_style = "sphinx"

add_module_names = True
add_function_parentheses = False

html_theme = "sphinx_rtd_theme"
html_show_sourcelink = False
html_show_sphinx = False
html_show_copyright = True

default_role = "any"
html_sourcelink_suffix = ""

intersphinx_mapping = {
    "derivative": ("https://derivative.readthedocs.io/en/latest/", None)
}

# -- Options for manual page output ---------------------------------------

# One entry per manual page. List of tuples
# (source start file, name, description, authors, manual section).
man_pages = [(master_doc, "pykoopman", "pykoopman Documentation", [author], 1)]

# If true, show URL addresses after external links.
# man_show_urls = False


# -- Extensions to the  Napoleon GoogleDocstring class ---------------------
# michaelgoerz.net/notes/extending-sphinx-napoleon-docstring-sections.html
from sphinx.ext.napoleon.docstring import GoogleDocstring  # noqa: E402


def parse_keys_section(self, section):
    return self._format_fields("Keys", self._consume_fields())


GoogleDocstring._parse_keys_section = parse_keys_section


def parse_attributes_section(self, section):
    return self._format_fields("Attributes", self._consume_fields())


GoogleDocstring._parse_attributes_section = parse_attributes_section


def parse_class_attributes_section(self, section):
    return self._format_fields("Class Attributes", self._consume_fields())


GoogleDocstring._parse_class_attributes_section = parse_class_attributes_section


# The default would describe every method in a "Methods:" section a second time.
def parse_methods_section(self, section):
    return self._format_fields("Methods", self._consume_fields(parse_type=False))


GoogleDocstring._parse_methods_section = parse_methods_section


def patched_parse(self):
    """
    we now patch the parse method to guarantee that the the above methods are
    assigned to the _section dict
    """
    self._sections["keys"] = self._parse_keys_section
    self._sections["class attributes"] = self._parse_class_attributes_section
    self._unpatched_parse()


GoogleDocstring._unpatched_parse = GoogleDocstring._parse
GoogleDocstring._parse = patched_parse
