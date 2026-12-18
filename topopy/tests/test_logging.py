"""
This module checks that each class logs its build steps at DEBUG on its own
module's logger, prints nothing, and that the debug argument is deprecated
"""

import logging

import nglpy as ngl
import pytest

import topopy

from .test_functions import generate_test_grid_2d, gerber

# The (logger, message prefix) pairs each build logs
STEPS = {
    topopy.TopologicalObject: {
        ("topopy.TopologicalObject", "Graph Preparation: "),
    },
    topopy.MergeTree: {
        ("topopy.TopologicalObject", "Graph Preparation: "),
        ("topopy.MergeTree", "Merge Tree Computation: "),
    },
    topopy.MorseComplex: {
        ("topopy.TopologicalObject", "Graph Preparation: "),
        ("topopy.MorseComplex", "Decomposition: "),
    },
    topopy.MorseSmaleComplex: {
        ("topopy.TopologicalObject", "Graph Preparation: "),
        ("topopy.MorseComplex", "Stable Decomposition: "),
        ("topopy.MorseComplex", "Unstable Decomposition: "),
        ("topopy.MorseSmaleComplex", "Decomposition: "),
    },
    # The default short circuit skips condensing the graph, so it logs no time
    topopy.ContourTree: {
        ("topopy.TopologicalObject", "Graph Preparation: "),
        ("topopy.MergeTree", "Join Tree Computation: "),
        ("topopy.MergeTree", "Split Tree Computation: "),
        ("topopy.ContourTree", "Networkx Tree construction: "),
        ("topopy.ContourTree", "Processing Tree: "),
        ("topopy.ContourTree", "Identifying branches: "),
        ("topopy.ContourTree", "Sorting Nodes: "),
    },
}
CLASSES = [pytest.param(cls, id=cls.__name__) for cls in STEPS]


def build(cls):
    X = generate_test_grid_2d(10)
    cls(graph=ngl.EmptyRegionGraph(max_neighbors=10)).build(X, gerber(X))


@pytest.mark.parametrize("cls", CLASSES)
def test_build_logs_its_steps(cls, caplog):
    caplog.set_level(logging.DEBUG, logger="topopy")
    build(cls)

    assert {record.levelno for record in caplog.records} == {logging.DEBUG}
    # Each message is a step name followed by its duration
    logged = {
        (record.name, record.getMessage().rsplit(" ", 2)[0] + " ")
        for record in caplog.records
    }
    assert logged == STEPS[cls]


@pytest.mark.parametrize("cls", CLASSES)
def test_build_prints_nothing(cls, caplog, capfd):
    # capfd also catches anything the C++ writes to the file descriptors
    caplog.set_level(logging.DEBUG, logger="topopy")
    build(cls)
    assert capfd.readouterr() == ("", "")


@pytest.mark.parametrize("cls", CLASSES)
def test_build_is_quiet_by_default(cls, caplog):
    build(cls)
    assert caplog.records == []


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("debug", [True, False])
def test_debug_is_deprecated(cls, debug):
    with pytest.warns(DeprecationWarning, match="debug is deprecated") as record:
        cls(debug=debug)
    # The warning points at the caller, not at topopy
    assert record[0].filename == __file__
