# Sphinx configuration for topopy's documentation.
#
# topopy must be installed (``pip install .``) so autodoc can import the
# compiled topopy._topology extension and read the package's version.
#
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import importlib.metadata

project = "topopy"
author = "Dan Maljovec"
copyright = "2018, Dan Maljovec"

# The installed package's version, so the docs always match the release
release = importlib.metadata.version("topopy")
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

autodoc_default_options = {
    "show-inheritance": True,
}
autodoc_member_order = "bysource"
# Show the annotations in the description so the signatures stay readable
autodoc_typehints = "description"
autodoc_typehints_format = "short"

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
}

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_logo = "_static/topopy.png"
