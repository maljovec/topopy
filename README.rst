topopy
======

.. badges

.. image:: https://img.shields.io/pypi/v/topopy.svg
        :target: https://pypi.python.org/pypi/topopy
        :alt: Latest Version on PyPI
.. image:: https://img.shields.io/pypi/dm/topopy.svg?label=PyPI%20downloads
        :target: https://pypi.org/project/topopy/
        :alt: PyPI downloads

.. image:: https://github.com/maljovec/topopy/actions/workflows/quality.yaml/badge.svg?branch=main
        :target: https://github.com/maljovec/topopy/actions
        :alt: Code Quality Test Results
.. image:: https://github.com/maljovec/topopy/actions/workflows/test.yaml/badge.svg?branch=main
        :target: https://github.com/maljovec/topopy/actions
        :alt: Test Suite Results

.. image:: https://coveralls.io/repos/github/maljovec/topopy/badge.svg?branch=main
        :target: https://coveralls.io/github/maljovec/topopy?branch=main
        :alt: Coveralls
.. image:: https://readthedocs.org/projects/topopy/badge/?version=latest
        :target: https://topopy.readthedocs.io/en/latest/?badge=latest
        :alt: ReadTheDocs

.. image:: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json
        :target: https://github.com/astral-sh/ruff
        :alt: Ruff
.. image:: https://img.shields.io/badge/License-BSD_3--Clause-blue.svg
        :target: https://opensource.org/licenses/BSD-3-Clause
        :alt: BSD 3-Clause License

.. end_badges

.. logo

.. image:: docs/_static/topopy.png
    :align: center
    :alt: topopy

.. end_logo

.. introduction

A library for computing topological data structures stemming from Morse Theory. Given a set of arbitrarily arranged points in any dimension, this library is able to construct approximate topological structures using a neighborhood graph to simulate manifold structures.

.. end_introduction

.. installation

Installation
~~~~~~~~~~~~

Install topopy and its dependencies with pip_::

    pip install topopy

Prebuilt wheels are available for Python 3.11 and newer on Linux, macOS, and
Windows, including free-threaded Python 3.14t and 3.15t. pip also installs
topopy's dependencies:

* scipy_
* numpy_
* scikit-learn_
* networkx_
* nglpy_

.. _pip: https://pip.pypa.io/en/stable/
.. _scipy: https://scipy.org/
.. _numpy: https://numpy.org/
.. _scikit-learn: https://scikit-learn.org/
.. _networkx: https://networkx.org/
.. _nglpy: https://github.com/maljovec/nglpy

Several threads can build topopy objects at once, and the C++ work runs in
parallel. Give each thread its own topopy object and its own nglpy graph:
building, ``set_persistence``, and ``check_duplicates`` change an object, so
don't share one while it changes. A finished object can be read from any
number of threads.

To build from source instead, you need a C++17 compiler. Clone the repository
and install it with pip, which also builds the C++ extension::

    git clone https://github.com/maljovec/topopy.git
    cd topopy
    pip install .

.. end_installation

.. usage

Example Usage
~~~~~~~~~~~~~

::

    import nglpy as ngl
    import numpy as np
    import topopy

    def hill(_x):
        _x = np.atleast_2d(_x)
        x = _x[:, 0]
        y = _x[:, 1]
        return np.exp(- ((x - .55)**2 + (y-.75)**2)/.125) + 0.01*(x+y)

    X = np.random.rand(100,2)
    Y = hill(X)
    graph = ngl.EmptyRegionGraph(beta=1.0, relaxed=False, p=2.0)

    msc = topopy.MorseSmaleComplex(graph=graph, normalization='feature')
    msc.build(X, Y)
    msc.get_partitions()

.. end_usage
