"""
This module will test the basic functionalities of
topopy.ContourTree and by proxy topopy.MergeTree
"""

import nglpy as ngl
import numpy as np
import pytest

import topopy

from .test_functions import generate_test_grid_2d, gerber


@pytest.fixture
def X():
    return generate_test_grid_2d(40)


@pytest.fixture
def Y(X):
    return gerber(X)


@pytest.fixture
def graph():
    return ngl.EmptyRegionGraph(max_neighbors=10)


@pytest.fixture
def ct(X, Y, graph):
    ct = topopy.ContourTree(graph=graph, debug=False)
    ct.build(X, Y)
    return ct


def test_debug(X, Y, graph, capsys):
    for short_circuit in [True, False]:
        ct = topopy.ContourTree(debug=True, short_circuit=short_circuit, graph=graph)
        ct.build(X, Y)

    output = capsys.readouterr().out
    for line in [
        "Graph Preparation:",
        "Split Tree Computation:",
        "Join Tree Computation:",
        "Networkx Tree construction:",
        "Processing Tree:",
        "Identifying branches:",
        "Condensing Graph:",
        "Sorting Nodes:",
    ]:
        assert line in output


@pytest.mark.parametrize(
    ("short_circuit", "nodes"), [(True, 24), (False, 71)], ids=["short", "full"]
)
def test_build(X, Y, graph, short_circuit, nodes):
    ct = topopy.ContourTree(graph=graph, short_circuit=short_circuit)
    ct.build(X, Y)

    # The 2D Gerber test function's contour tree is a tree
    assert len(ct.superNodes) == nodes
    assert len(ct.superArcs) == nodes - 1


@pytest.mark.parametrize(
    ("level", "seeds"),
    [(np.min, 2), (lambda Y: 0.5, 4), (np.max, 2)],
    ids=["min", "0.5", "max"],
)
def test_get_seeds(ct, Y, level, seeds):
    assert len(ct.get_seeds(level(Y))) == seeds
