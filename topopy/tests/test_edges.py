"""
This module will test how graph edges are handed to the C++ code
"""

from unittest import TestCase

import nglpy as ngl
import numpy as np

from topopy._topology import MergeTreeFloat, MorseComplexFloat
from topopy.TopologicalObject import _edge_array

from .test_functions import generate_test_grid_2d


class FullGraphOnly(object):
    """A graph like released nglpy versions, which have no edges()"""

    def __init__(self, neighborhoods):
        self.neighborhoods = neighborhoods

    def full_graph(self):
        return self.neighborhoods


class WithEdges(FullGraphOnly):
    """A graph like newer nglpy versions, which provide edges()"""

    def __init__(self, neighborhoods, edges):
        super(WithEdges, self).__init__(neighborhoods)
        self._edges = edges

    def edges(self):
        return self._edges


def expected_edges(neighborhoods):
    pairs = {(min(i, j), max(i, j)) for i, js in neighborhoods.items() for j in js}
    return np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)


class TestEdgeArray(TestCase):
    def test_from_full_graph(self):
        # Neighborhoods need not be symmetric; each edge is kept once
        neighborhoods = {0: (3, 1), 1: (0,), 2: (), 3: (2,), 4: (2, 0)}
        edges = _edge_array(FullGraphOnly(neighborhoods))

        self.assertEqual(edges.dtype, np.int64)
        np.testing.assert_array_equal(edges, [[0, 1], [0, 3], [0, 4], [2, 3], [2, 4]])

    def test_from_empty_full_graph(self):
        edges = _edge_array(FullGraphOnly({0: (), 1: ()}))
        self.assertEqual(edges.shape, (0, 2))
        self.assertEqual(edges.dtype, np.int64)

    def test_prefers_edges(self):
        provided = np.array([[0, 1], [1, 2]], dtype=np.int32)
        edges = _edge_array(WithEdges({0: (5,)}, provided))

        self.assertEqual(edges.dtype, np.int64)
        np.testing.assert_array_equal(edges, provided)

    def test_matches_nglpy(self):
        X = generate_test_grid_2d(10)
        graph = ngl.EmptyRegionGraph(max_neighbors=10)
        graph.build(X)
        neighborhoods = graph.full_graph()

        expected = expected_edges(neighborhoods)
        np.testing.assert_array_equal(_edge_array(graph), expected)
        np.testing.assert_array_equal(
            _edge_array(FullGraphOnly(neighborhoods)), expected
        )


class TestBindingInputs(TestCase):
    def setUp(self):
        self.X = np.array([[0.0], [1.0], [2.0]])
        self.Y = np.array([0.0, 1.0, 0.0])
        self.w = np.ones(3)
        self.edges = np.array([[0, 1], [1, 2]], dtype=np.int64)

    def test_edge_out_of_range(self):
        for bad in ([[0, 3]], [[-1, 0]]):
            edges = np.array(bad, dtype=np.int64)
            with self.assertRaises(IndexError):
                MergeTreeFloat(self.X, self.Y, "steepest", edges)
            with self.assertRaises(IndexError):
                MorseComplexFloat(
                    self.X, self.Y, "steepest", "difference", self.w, edges
                )

    def test_mismatched_rows(self):
        with self.assertRaises(ValueError):
            MergeTreeFloat(self.X, self.Y[:2], "steepest", self.edges)
        with self.assertRaises(ValueError):
            MorseComplexFloat(
                self.X, self.Y, "steepest", "difference", self.w[:2], self.edges
            )

    def test_edge_direction_and_order_do_not_matter(self):
        tree = MergeTreeFloat(self.X, self.Y, "steepest", self.edges)
        flipped = MergeTreeFloat(
            self.X, self.Y, "steepest", self.edges[::-1, ::-1].copy()
        )
        self.assertEqual(tree.Edges(), flipped.Edges())
        self.assertEqual(tree.AugmentedEdges(), flipped.AugmentedEdges())
