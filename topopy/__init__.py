"""TopoPy - Topological constructs for Python.

TopoPy is a Python package for constructing approximate topological constructs
in arbitrary dimensions using a neighborhood graph structure for approximating
local gradient.

"""

import importlib.metadata

from .ContourTree import ContourTree
from .MergeTree import MergeTree
from .MorseComplex import MorseComplex
from .MorseSmaleComplex import MorseSmaleComplex

# These lines ensure that we do not have to do something like:
# 'from contrib.MorseSmaleComplex import MorseSmaleComplex' outside of
# this submodule
from .TopologicalObject import TopologicalObject

__all__ = [
    "ContourTree",
    "MergeTree",
    "MorseComplex",
    "MorseSmaleComplex",
    "TopologicalObject",
]

try:
    __version__ = importlib.metadata.version("topopy")
except importlib.metadata.PackageNotFoundError:  # pragma: no cover
    # Running from a source tree without installed metadata
    __version__ = "0+unknown"
