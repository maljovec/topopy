"""
This module will test how graph edges are handed to the C++ code
"""

import nglpy as ngl
import numpy as np
import pytest

from topopy._topology import MergeTreeFloat, MorseComplexFloat
from topopy.TopologicalObject import _edge_array

from .test_functions import generate_test_grid_2d


class FullGraphOnly:
    """A graph like released nglpy versions, which have no edges()"""

    def __init__(self, neighborhoods):
        self.neighborhoods = neighborhoods

    def full_graph(self):
        return self.neighborhoods


class WithEdges(FullGraphOnly):
    """A graph like newer nglpy versions, which provide edges()"""

    def __init__(self, neighborhoods, edges):
        super().__init__(neighborhoods)
        self._edges = edges

    def edges(self):
        return self._edges


def expected_edges(neighborhoods):
    pairs = {(min(i, j), max(i, j)) for i, js in neighborhoods.items() for j in js}
    return np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)


def test_from_full_graph():
    # Neighborhoods need not be symmetric; each edge is kept once
    neighborhoods = {0: (3, 1), 1: (0,), 2: (), 3: (2,), 4: (2, 0)}
    edges = _edge_array(FullGraphOnly(neighborhoods))

    assert edges.dtype == np.int64
    np.testing.assert_array_equal(edges, [[0, 1], [0, 3], [0, 4], [2, 3], [2, 4]])


def test_from_empty_full_graph():
    edges = _edge_array(FullGraphOnly({0: (), 1: ()}))
    assert edges.shape == (0, 2)
    assert edges.dtype == np.int64


def test_prefers_edges():
    provided = np.array([[0, 1], [1, 2]], dtype=np.int32)
    edges = _edge_array(WithEdges({0: (5,)}, provided))

    assert edges.dtype == np.int64
    np.testing.assert_array_equal(edges, provided)


def test_matches_nglpy():
    X = generate_test_grid_2d(10)
    graph = ngl.EmptyRegionGraph(max_neighbors=10)
    graph.build(X)
    neighborhoods = graph.full_graph()

    expected = expected_edges(neighborhoods)
    np.testing.assert_array_equal(_edge_array(graph), expected)
    np.testing.assert_array_equal(_edge_array(FullGraphOnly(neighborhoods)), expected)


# A path through three points
X = np.array([[0.0], [1.0], [2.0]])
Y = np.array([0.0, 1.0, 0.0])
W = np.ones(3)
EDGES = np.array([[0, 1], [1, 2]], dtype=np.int64)


@pytest.mark.parametrize("bad", [[[0, 3]], [[-1, 0]]], ids=["past-end", "negative"])
def test_edge_out_of_range(bad):
    edges = np.array(bad, dtype=np.int64)
    with pytest.raises(IndexError):
        MergeTreeFloat(X, Y, "steepest", edges)
    with pytest.raises(IndexError):
        MorseComplexFloat(X, Y, "steepest", "difference", W, edges)


def test_mismatched_rows():
    with pytest.raises(ValueError):
        MergeTreeFloat(X, Y[:2], "steepest", EDGES)
    with pytest.raises(ValueError):
        MorseComplexFloat(X, Y, "steepest", "difference", W[:2], EDGES)


def test_edge_direction_and_order_do_not_matter():
    tree = MergeTreeFloat(X, Y, "steepest", EDGES)
    flipped = MergeTreeFloat(X, Y, "steepest", EDGES[::-1, ::-1].copy())
    assert tree.Edges() == flipped.Edges()
    assert tree.AugmentedEdges() == flipped.AugmentedEdges()
