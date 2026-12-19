"""
This module will test the basic functionalities of
topopy.MergeTree
"""

import networkx as nx
import nglpy as ngl
import numpy as np
import pytest

import topopy

from .graphs import FixedGraph, knn_edges, path_edges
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


@pytest.mark.parametrize(("sign", "leaves"), [(1, 9), (-1, 4)], ids=["split", "join"])
def test_merge_tree(X, Y, graph, sign, leaves):
    mt = topopy.MergeTree(graph=graph)
    mt.build(X, sign * Y)

    # The 2D Gerber test function's split tree (and join tree of -Y)
    assert len(mt.leaves) == leaves
    assert len(mt.branches) == leaves - 1


def build_on_path(Y):
    mt = topopy.MergeTree(graph=FixedGraph(path_edges(len(Y))))
    mt.build(np.arange(len(Y), dtype=float).reshape(-1, 1), np.asarray(Y, dtype=float))
    return mt


def test_tied_neighbors_stay_connected():
    mt = build_on_path([0.0, 1.0, 1.0, 2.0])

    # The tied points are regular, so one arc runs from the minimum to the root
    assert mt.nodes == {0: 0.0, 3: 2.0}
    assert mt.edges == {(0, 3)}
    assert mt.augmentedEdges == {(0, 3): [1, 2, 3]}


def test_root_that_joins_components():
    mt = build_on_path([0.0, 2.0, 1.0])

    assert mt.edges == {(0, 1), (2, 1)}
    assert mt.root == 1
    assert mt.branches == {1}
    assert mt.leaves == {0, 2}


def test_single_point():
    mt = build_on_path([1.0])

    assert mt.nodes == {0: 1.0}
    assert mt.edges == set()
    assert mt.leaves == set()


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("sign", [1, -1], ids=["split", "join"])
def test_tied_values_give_a_tree(seed, sign):
    rng = np.random.default_rng(seed)
    X = rng.random((200, 2))
    # Only a handful of distinct values, so most neighbors are tied
    Y = np.floor(5 * rng.random(200))
    edges = knn_edges(X, 6)
    assert nx.is_connected(nx.Graph(edges.tolist()))

    mt = topopy.MergeTree(graph=FixedGraph(edges))
    mt.build(X, sign * Y)

    # Ordered by value, then index, the leaves are the points with no lower
    # neighbor, apart from the root, which tops the tree
    rank = np.argsort(np.lexsort((np.arange(200), sign * Y)))
    has_lower = np.zeros(200, dtype=bool)
    for a, b in edges:
        has_lower[max(a, b, key=rank.__getitem__)] = True
    assert mt.leaves == set(np.flatnonzero(~has_lower).tolist()) - {mt.root}

    tree = nx.Graph()
    tree.add_nodes_from(mt.nodes)
    tree.add_edges_from(mt.edges)
    assert nx.is_tree(tree)
    # Every point is a node or lies on exactly one arc
    on_arcs = [idx for arc in mt.augmentedEdges.values() for idx in arc]
    assert len(on_arcs) == len(set(on_arcs))
    assert set(on_arcs) | set(mt.nodes) == set(range(200))
