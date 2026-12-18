"""
This module will test the basic functionalities of
topopy.MergeTree
"""

import nglpy as ngl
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


def test_debug(X, Y, graph, capsys):
    mt = topopy.MergeTree(debug=True, graph=graph)
    mt.build(X, Y)

    output = capsys.readouterr().out
    assert "Graph Preparation:" in output
    assert "Merge Tree Computation:" in output


@pytest.mark.parametrize(("sign", "leaves"), [(1, 9), (-1, 4)], ids=["split", "join"])
def test_merge_tree(X, Y, graph, sign, leaves):
    mt = topopy.MergeTree(debug=False, graph=graph)
    mt.build(X, sign * Y)

    # The 2D Gerber test function's split tree (and join tree of -Y)
    assert len(mt.leaves) == leaves
    assert len(mt.branches) == leaves - 1
