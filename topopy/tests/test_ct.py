"""
This module will test the basic functionalities of
topopy.ContourTree and by proxy topopy.MergeTree
"""

import nglpy as ngl
import numpy as np
import pytest

import topopy

from .graphs import FixedGraph, path_edges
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
    ct = topopy.ContourTree(graph=graph)
    ct.build(X, Y)
    return ct


@pytest.mark.parametrize("short_circuit", [True, False], ids=["short", "full"])
def test_build(X, Y, graph, short_circuit):
    ct = topopy.ContourTree(graph=graph, short_circuit=short_circuit)
    ct.build(X, Y)

    # The 2D Gerber test function's contour tree is a tree with 13 extrema and
    # 11 saddles, however much of it is augmented
    assert len(ct.superNodes) == 24
    assert len(ct.superArcs) == 23


@pytest.mark.parametrize("short_circuit", [True, False], ids=["short", "full"])
@pytest.mark.parametrize(
    ("values", "arcs"),
    [
        # Tied neighbors are regular points on one arc
        ([0.0, 1.0, 1.0, 2.0], [(0, 3)]),
        ([1.0, 1.0, 1.0], [(0, 2)]),
        # The global maximum joins two components
        ([0.0, 2.0, 1.0], [(0, 1), (2, 1)]),
        # The global minimum splits into two components
        ([2.0, 0.0, 1.0], [(1, 0), (1, 2)]),
    ],
)
def test_path(values, arcs, short_circuit):
    ct = topopy.ContourTree(
        graph=FixedGraph(path_edges(len(values))), short_circuit=short_circuit
    )
    ct.build(np.arange(len(values), dtype=float).reshape(-1, 1), np.array(values))

    assert sorted(ct.superArcs) == arcs


@pytest.mark.parametrize(
    ("level", "seeds"),
    [(np.min, 2), (lambda Y: 0.5, 4), (np.max, 2)],
    ids=["min", "0.5", "max"],
)
def test_get_seeds(ct, Y, level, seeds):
    assert len(ct.get_seeds(level(Y))) == seeds
