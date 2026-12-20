"""
This module will test the basic functionalities of
topopy.TopologicalObject
"""

import warnings

import nglpy as ngl
import numpy as np
import pytest
import sklearn.preprocessing

import topopy

from .test_functions import generate_test_grid_2d, gerber


@pytest.fixture
def X():
    return generate_test_grid_2d(10)


@pytest.fixture
def Y(X):
    return gerber(X)


@pytest.fixture
def graph():
    return ngl.EmptyRegionGraph(max_neighbors=10)


@pytest.fixture
def to(X, Y, graph):
    to = topopy.TopologicalObject(graph=graph)
    to.build(X, Y)
    return to


# Eleven points: ten copies of (1, 1) and one (0, 0)
DUPLICATES = np.vstack((np.ones((10, 2)), [[0, 0]]))
SCALAR_Y = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 100])
VECTOR_Y = np.array(
    [
        [0, 9],
        [1, 8],
        [2, 7],
        [3, 6],
        [4, 5],
        [5, 4],
        [6, 3],
        [7, 2],
        [8, 1],
        [9, 0],
        [100, 0],
    ]
)


def test_aggregation_default():
    # The default aggregator can change, so only check the sizes
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x, y = topopy.TopologicalObject.aggregate_duplicates(DUPLICATES, SCALAR_Y)
    assert len(x) == 2
    assert len(y) == 2


@pytest.mark.parametrize(
    ("Y", "aggregator", "expected"),
    [
        (SCALAR_Y, "min", [0, 100]),
        (SCALAR_Y, "max", [9, 100]),
        (SCALAR_Y, "mean", [4.5, 100]),
        (SCALAR_Y, "average", [4.5, 100]),
        (SCALAR_Y, "median", [4.5, 100]),
        (VECTOR_Y, "min", [[0, 0], [100, 0]]),
        (VECTOR_Y, "max", [[9, 9], [100, 0]]),
        (VECTOR_Y, "mean", [[4.5, 4.5], [100, 0]]),
        (VECTOR_Y, "median", [[4.5, 4.5], [100, 0]]),
        (VECTOR_Y, "first", [[0, 9], [100, 0]]),
        (VECTOR_Y, "last", [[9, 0], [100, 0]]),
        (VECTOR_Y, lambda x: x[0], [[0, 9], [100, 0]]),
    ],
    ids=[
        "scalar-min",
        "scalar-max",
        "scalar-mean",
        "scalar-average",
        "scalar-median",
        "vector-min",
        "vector-max",
        "vector-mean",
        "vector-median",
        "vector-first",
        "vector-last",
        "vector-callable",
    ],
)
def test_aggregation(Y, aggregator, expected):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x, y = topopy.TopologicalObject.aggregate_duplicates(DUPLICATES, Y, aggregator)
    assert x.tolist() == [[1, 1], [0, 0]]
    assert y.tolist() == expected


def test_aggregation_invalid():
    with pytest.warns(
        UserWarning,
        match='Aggregator "invalid" not understood. Skipping sample aggregation.',
    ):
        x, y = topopy.TopologicalObject.aggregate_duplicates(
            DUPLICATES, VECTOR_Y, "invalid"
        )
    assert x.tolist() == DUPLICATES.tolist()
    assert y.tolist() == VECTOR_Y.tolist()


def test_aggregation_without_duplicates():
    X = np.array([[0, 0], [0, 1]])
    Y = np.array([0, 1])
    x, y = topopy.TopologicalObject.aggregate_duplicates(X, Y)
    assert x.tolist() == X.tolist()
    assert y.tolist() == Y.tolist()


class EdgeGraph:
    """A fixed graph, so the result does not depend on nglpy."""

    def __init__(self, edges):
        self._edges = np.asarray(edges, dtype=np.int64)

    def build(self, X):
        self.X = X

    def edges(self):
        return self._edges

    def neighbors(self, idx):
        return []


def test_aggregation_keeps_input_order():
    X = np.array([[3.0], [1.0], [2.0], [1.0]])
    Y = np.array([30.0, 10.0, 20.0, 12.0])
    graph = EdgeGraph([(0, 1), (1, 2)])
    to = topopy.TopologicalObject(graph=graph, aggregator="mean")
    with pytest.warns(UserWarning, match="Original size: 4 vs. New size: 3"):
        to.build(X, Y)

    assert to.X.ravel().tolist() == [3.0, 1.0, 2.0]
    assert to.Y.tolist() == [30.0, 11.0, 20.0]
    assert to.unique_index.tolist() == [0, 1, 2, 1]
    # The graph is built on the deduplicated points in that order too
    assert graph.X.ravel().tolist() == [3.0, 1.0, 2.0]


def test_unique_index_maps_input_rows():
    to = topopy.TopologicalObject(
        aggregator="first", graph=ngl.EmptyRegionGraph(max_neighbors=10)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        to.build(DUPLICATES, SCALAR_Y)
    assert to.unique_index.tolist() == [0] * 10 + [1]
    np.testing.assert_array_equal(to.X[to.unique_index], DUPLICATES)


@pytest.mark.parametrize("aggregator", [None, "mean"])
def test_unique_index_without_duplicates(X, Y, graph, aggregator):
    to = topopy.TopologicalObject(graph=graph, aggregator=aggregator)
    to.build(X, Y)
    np.testing.assert_array_equal(to.unique_index, np.arange(len(X)))
    np.testing.assert_array_equal(to.X, X)


def test_build_with_duplicates():
    # Duplicates are an error unless an aggregator is given
    with pytest.raises(ValueError, match="Domain space has duplicates"):
        topopy.TopologicalObject().build(DUPLICATES, SCALAR_Y)

    graph = ngl.EmptyRegionGraph(max_neighbors=10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        topopy.TopologicalObject(aggregator="mean", graph=graph).build(
            DUPLICATES, SCALAR_Y
        )


def test_empty():
    """Test the ability to handle None objects as input"""
    topopy.TopologicalObject().build(None, None)


def normalized(X, normalization):
    if normalization == "feature":
        return sklearn.preprocessing.MinMaxScaler().fit_transform(np.atleast_2d(X))
    if normalization == "zscore":
        return sklearn.preprocessing.scale(X, axis=0, with_mean=True, with_std=True)
    return X


@pytest.mark.parametrize("normalization", ["feature", "zscore", "none"])
def test_get_normed_x(X, Y, graph, normalization):
    expected = normalized(X, normalization)
    to = topopy.TopologicalObject(normalization=normalization, graph=graph)
    to.build(X, Y)

    for col in range(expected.shape[1]):
        np.testing.assert_array_equal(to.get_normed_x(cols=col), expected[:, col])

    for row in range(expected.shape[0]):
        np.testing.assert_array_equal(to.get_normed_x(row).flatten(), expected[row])
        for col in range(expected.shape[1]):
            assert to.get_normed_x(row, col) == expected[row, col]

    # Several rows, several columns, and everything
    np.testing.assert_array_equal(
        to.get_normed_x(list(range(expected.shape[0])), 0), expected[:, 0]
    )
    np.testing.assert_array_equal(
        to.get_normed_x(0, list(range(expected.shape[1]))).flatten(), expected[0]
    )
    np.testing.assert_array_equal(to.get_normed_x(), expected)


def test_get_x(to, X):
    for col in range(X.shape[1]):
        np.testing.assert_array_equal(to.get_x(cols=col), X[:, col])

    for row in range(X.shape[0]):
        np.testing.assert_array_equal(np.ravel(to.get_x(row)), X[row])
        for col in range(X.shape[1]):
            assert to.get_x(row, col) == X[row, col]

    # Several rows, several columns, everything, and nothing
    np.testing.assert_array_equal(to.get_x(list(range(X.shape[0])), 0), X[:, 0])
    np.testing.assert_array_equal(np.ravel(to.get_x(0, list(range(X.shape[1])))), X[0])
    np.testing.assert_array_equal(to.get_x(), X)
    assert isinstance(to.get_x([]), np.ndarray)
    assert to.get_x([]).shape == (0, X.shape[1])


def test_get_y(to, Y):
    for row in range(len(Y)):
        assert to.get_y(row) == Y[row]

    # Several rows, everything, and nothing
    np.testing.assert_array_equal(to.get_y(list(range(len(Y)))), Y)
    np.testing.assert_array_equal(to.get_y(), Y)
    assert isinstance(to.get_y(0), np.ndarray)
    assert isinstance(to.get_y([]), np.ndarray)
    assert to.get_y([]).shape == (0,)


def test_neighbors(to):
    assert set(to.get_neighbors(0)) == {10, 1}


def test_reset(to):
    to.reset()

    assert to.X == []
    assert to.Y == []
    assert to.Xnorm == []
    assert isinstance(to.get_y(), np.ndarray)
    assert len(to.get_y()) == 0
    assert len(to.unique_index) == 0


def test_shape_functions(to, X):
    assert to.get_dimensionality() == X.shape[1]
    assert to.get_sample_size() == X.shape[0]
