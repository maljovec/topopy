"""
This module will test the basic functionalities of
topopy.ContourTree and by proxy topopy.MergeTree
"""

import networkx as nx
import nglpy as ngl
import numpy as np
import pytest
from scipy.spatial import Delaunay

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


def random_cloud(seed, decimals=None):
    rng = np.random.default_rng(seed)
    X = rng.random((300, 2))
    Y = np.sin(6 * X[:, 0]) * np.cos(6 * X[:, 1]) + 0.1 * rng.random(300)
    if decimals is not None:
        Y = np.round(Y, decimals)
    return X, Y


def delaunay_edges(X):
    """The edges of the Delaunay triangulation of 2D points."""
    triangles = Delaunay(X).simplices
    edges = np.vstack(
        [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [0, 2]]]
    )
    return np.unique(np.sort(edges, axis=1), axis=0)


def merge_tree_edges(edges, values):
    """The merge tree edges of a graph whose vertices have the given values."""
    nodes = np.unique(edges)
    relabel = {node: i for i, node in enumerate(nodes)}
    mt = topopy.MergeTree(
        graph=FixedGraph([(relabel[a], relabel[b]) for a, b in edges])
    )
    mt.build(np.arange(len(nodes), dtype=float).reshape(-1, 1), values[nodes])
    return {(nodes[a], nodes[b]) for a, b in mt.edges}


@pytest.mark.parametrize("decimals", [None, 1], ids=["distinct", "tied"])
@pytest.mark.parametrize("seed", range(5))
def test_random_cloud_gives_a_tree(seed, decimals):
    X, Y = random_cloud(seed, decimals)
    edges = knn_edges(X, 6)
    assert nx.is_connected(nx.Graph(edges.tolist()))

    full = topopy.ContourTree(graph=FixedGraph(edges), short_circuit=False)
    full.build(X, Y)
    assert len(full.edges) == len(Y) - 1
    assert nx.is_tree(nx.Graph(full.edges))

    short = topopy.ContourTree(graph=FixedGraph(edges), short_circuit=True)
    short.build(X, Y)
    assert nx.is_tree(nx.Graph(short.edges))


@pytest.mark.parametrize("decimals", [None, 1], ids=["distinct", "tied"])
@pytest.mark.parametrize("seed", range(5))
def test_triangulated_cloud_matches_its_merge_trees(seed, decimals):
    # A triangulated disk is simply connected, so its contour tree is well
    # defined: sweeping it up and down gives back the data's merge trees
    X, Y = random_cloud(seed, decimals)
    edges = delaunay_edges(X)

    arcs = {}
    for short_circuit in (True, False):
        ct = topopy.ContourTree(graph=FixedGraph(edges), short_circuit=short_circuit)
        ct.build(X, Y)
        arcs[short_circuit] = set(ct.superArcs)
        for sign in (1, -1):
            assert merge_tree_edges(list(ct.superArcs), sign * ct._rank) == (
                merge_tree_edges(edges, sign * ct._rank)
            )

    assert arcs[True] == arcs[False]


def check_seeds(ct, Y, threshold):
    seeds = ct.get_seeds(threshold)
    crossing = [(a, b) for a, b in ct.superArcs if Y[a] < threshold < Y[b]]
    on_threshold = [node for node in ct.superNodes if Y[node] == threshold]
    assert len(seeds) == 2 * (len(crossing) + len(on_threshold))

    pairs = list(zip(seeds[::2], seeds[1::2], strict=True))
    for below, above in pairs[: len(crossing)]:
        assert Y[below] < threshold <= Y[above]
    assert pairs[len(crossing) :] == [(node, node) for node in on_threshold]


@pytest.mark.parametrize("short_circuit", [True, False], ids=["short", "full"])
def test_get_seeds_on_every_arc(X, Y, graph, short_circuit):
    ct = topopy.ContourTree(graph=graph, short_circuit=short_circuit)
    ct.build(X, Y)

    for threshold in np.linspace(Y.min(), Y.max(), 41):
        check_seeds(ct, Y, threshold)
    for node in ct.superNodes:
        check_seeds(ct, Y, Y[node])


@pytest.mark.parametrize("short_circuit", [True, False], ids=["short", "full"])
@pytest.mark.parametrize("seed", range(3))
def test_get_seeds_on_triangulated_cloud(seed, short_circuit):
    X, Y = random_cloud(seed, 1)
    ct = topopy.ContourTree(
        graph=FixedGraph(delaunay_edges(X)), short_circuit=short_circuit
    )
    ct.build(X, Y)

    for threshold in np.linspace(Y.min(), Y.max(), 41):
        check_seeds(ct, Y, threshold)
